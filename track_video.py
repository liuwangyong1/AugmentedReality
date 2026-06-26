"""视频逐帧多边形校正：首帧画多边形标定 → TrackSession 逐帧估 H → 输出标注视频。

用法：
  # 基本用法（首帧暂停画多边形）
  uv run python track_video.py 输入.mp4 -o out_video/annotated.mp4

  # 已有多边形坐标
  uv run python track_video.py 输入.mp4 -o out_video/annotated.mp4 --polygon "100,100 380,100 380,380 100,380"

  # 实时预览（按 q 退出）
  uv run python track_video.py 输入.mp4 --show

  # 每 5 帧才重估一次 H（中间帧复用，省算力）
  uv run python track_video.py 输入.mp4 -o out_video/annotated.mp4 --every 5

  # 强制 ECC 降级
  uv run python track_video.py 输入.mp4 -o out_video/annotated.mp4 --force-ecc

首帧暂停进行多边形交互画标注（或用 --polygon/--polygon-file 指定），
后续帧用 TrackSession 逐帧估 H（关键帧优先 → 链式匹配 → ECC 降级）。
输出为标注视频（不拼接），每帧画多边形(绿=跟随/灰=原位) + HUD。
日志打印与 track_pics.py 一致。
输出目录默认 out_video。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from calibrate import _draw_polygon, _load_polygon_file, _parse_inline
from augmented_reality import angles, drift
from augmented_reality.homography import HomographyResult
from augmented_reality.session import FrameRecord, SessionConfig, TrackSession, crop_black_borders


def draw_polygon(image: np.ndarray, polygon: np.ndarray, color, thickness=2) -> None:
    pts = polygon.reshape(-1, 1, 2).astype(np.int32)
    cv2.polylines(image, [pts], isClosed=True, color=color, thickness=thickness)


def _get_polygon(args, frame: np.ndarray) -> np.ndarray:
    """获取多边形。无任何多边形参数时，默认进入交互画标注（首帧暂停）。"""
    if args.polygon_file:
        return _load_polygon_file(args.polygon_file)
    if args.polygon:
        return _parse_inline(args.polygon)
    print("未提供多边形参数，首帧将进入交互画标注（左键加点，回车/右键完成，Esc 取消）")
    return _draw_polygon(frame, max_display=args.max_display)


def overlay_hud(canvas, rec, frame_idx, keyframe_idx, drift_thresh, frame_shape):
    """左上角叠加状态文字（英文，OpenCV Hershey 字体不支持中文）。"""
    status = "FAIL" if rec.method == "failed" else "OK"
    head_color = (0, 0, 255) if rec.method == "failed" else (0, 200, 0)
    lines = [
        f"frame {frame_idx}  [{status}]  method={rec.method}  ref={rec.matched_ref_idx}  kf={keyframe_idx}",
    ]
    if rec.method != "failed":
        lines.append(f"feat={rec.num_features} match={rec.num_matched} inlier={rec.num_inliers} ov={rec.overlap_ratio:.2f}")
        if rec.H_0_to_cur:
            H_0_cur = np.array(rec.H_0_to_cur, dtype=np.float64)
            res = HomographyResult(H=H_0_cur, num_good=rec.num_matched,
                                   num_inliers=rec.num_inliers, ok=True)
            report = drift.evaluate(res, frame_shape, drift_thresh_px=drift_thresh)
            tag = "ALARM" if report.alarm else "ok"
            if report.ok:
                lines.append(f"drift_max={report.max_disp_px:.0f}px [{tag}]")
            ang = angles.estimate_angles(H_0_cur, frame_shape)
            if ang.focal_px:
                lines.append(f"pan={ang.pan_deg:+.1f} tilt={ang.tilt_deg:+.1f} roll={ang.roll_deg:+.1f} (f={ang.focal_px:.0f})")
            else:
                lines.append(f"roll~={ang.roll_simple_deg:+.1f} (pan/tilt n/a)")

    y = 24
    for i, text in enumerate(lines):
        color = head_color if i == 0 else (255, 255, 255)
        cv2.putText(canvas, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
        cv2.putText(canvas, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
        y += 24


def _print_frame_log(rec, drift_thresh, frame_shape, keyframe_idx):
    """与 track_pics.py 一致的日志格式。"""
    status = "失败" if rec.method == "failed" else "OK"
    print(f"[帧 {rec.index:04d}] {status} method={rec.method} ref={rec.matched_ref_idx} "
          f"keyframe={keyframe_idx}")
    if rec.method == "failed":
        print(f"  特征={rec.num_features}（匹配失败）")
        return
    print(f"  特征={rec.num_features} 匹配={rec.num_matched} 内点={rec.num_inliers} "
          f"重叠率={rec.overlap_ratio:.2f}")
    if rec.H_0_to_cur:
        H_0_cur = np.array(rec.H_0_to_cur, dtype=np.float64)
        res = HomographyResult(H=H_0_cur, num_good=rec.num_matched,
                               num_inliers=rec.num_inliers, ok=True)
        report = drift.evaluate(res, frame_shape, drift_thresh_px=drift_thresh)
        tag = "[告警]" if report.alarm else "正常"
        print(f"  [偏移] {tag}: {report.reason}")
        if report.ok:
            print(f"         最大角位移={report.max_disp_px:.1f}px 平均={report.mean_disp_px:.1f}px")
        ang = angles.estimate_angles(H_0_cur, frame_shape)
        if ang.focal_px:
            print(f"  [角度] pan={ang.pan_deg:+.2f}° tilt={ang.tilt_deg:+.2f}° "
                  f"roll={ang.roll_deg:+.2f}° (f≈{ang.focal_px:.0f}px)")
        else:
            print(f"  [角度] f 自标定失败 -> roll≈{ang.roll_simple_deg:+.2f}°（pan/tilt 不可分离）")


def _fit_frame(frame, target_size):
    """裁剪+缩放帧到目标尺寸（统一画幅，保证 VideoWriter 输出一致）。"""
    tw, th = target_size
    fh, fw = frame.shape[:2]
    # 先裁剪到目标比例（居中裁剪）
    target_ratio = tw / th
    frame_ratio = fw / fh
    if frame_ratio > target_ratio:
        # 太宽，裁左右
        new_w = int(fh * target_ratio)
        x0 = (fw - new_w) // 2
        frame = frame[:, x0:x0 + new_w]
    elif frame_ratio < target_ratio:
        # 太高，裁上下
        new_h = int(fw / target_ratio)
        y0 = (fh - new_h) // 2
        frame = frame[y0:y0 + new_h, :]
    # 缩放到精确尺寸
    if frame.shape[1] != tw or frame.shape[0] != th:
        frame = cv2.resize(frame, (tw, th))
    return frame


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="视频逐帧多边形校正（首帧画多边形 -> TrackSession）")
    ap.add_argument("video", help="输入视频路径")
    ap.add_argument("-o", "--out", default=None, help="输出标注视频路径（默认 out_video/annotated.mp4）")
    ap.add_argument("--polygon-file", help="多边形 JSON 文件（可选，无则首帧交互画）")
    ap.add_argument("--polygon", help="内联多边形 x,y x,y ...（可选，无则首帧交互画）")
    ap.add_argument("--max-display", type=int, default=1280, help="交互画窗口最长边像素上限")
    ap.add_argument("--every", type=int, default=1,
                    help="每 N 帧重估一次 H，中间帧复用上次结果（默认 1=逐帧）")
    ap.add_argument("--show", action="store_true", help="实时预览窗口（q 退出）")
    ap.add_argument("--drift-thresh", type=float, default=15.0, help="角位移告警阈值(px)")
    ap.add_argument("--force-ecc", action="store_true", help="强制所有帧走 ECC（跳过 ORB）")
    ap.add_argument("--keyframe-overlap", type=float, default=0.3, help="关键帧特征点交集/并集比阈值")
    args = ap.parse_args(argv)

    if args.every < 1:
        print("--every 必须 >= 1", file=sys.stderr)
        return 1

    # 输出目录
    out_dir = Path("out_video")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out or str(out_dir / "annotated.mp4")

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"读不到视频: {args.video}", file=sys.stderr)
        return 1

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    # 读首帧
    ok, first_frame = cap.read()
    if not ok:
        print("读不到首帧", file=sys.stderr)
        cap.release()
        return 1
    first_frame = crop_black_borders(first_frame)
    fh, fw = first_frame.shape[:2]
    target_size = (fw, fh)  # 统一输出尺寸（基于首帧裁剪后画幅）

    # 首帧画多边形（暂停式交互画 或 命令行指定）
    polygon = _get_polygon(args, first_frame)

    # 创建会话
    cfg = SessionConfig(force_ecc=args.force_ecc, keyframe_min_overlap=args.keyframe_overlap)
    sess = TrackSession(out_dir, polygon, config=cfg)

    # 视频写入器
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (fw, fh))
    if not writer.isOpened():
        print(f"无法创建输出视频: {out_path}", file=sys.stderr)
        cap.release()
        return 1

    frame_idx = 0
    fail = 0
    alarm = 0
    try:
        # 处理首帧（直接传帧，不走 process_frame 的图片路径读取）
        rec = sess._process_first(args.video + "#frame0", first_frame)
        if rec.method == "failed":
            fail += 1

        # 画首帧输出
        canvas = first_frame.copy()
        draw_polygon(canvas, polygon, (160, 160, 160), 1)
        if rec.polygon_cur:
            draw_polygon(canvas, np.array(rec.polygon_cur), (0, 255, 0), 2)
        overlay_hud(canvas, rec, frame_idx, sess.keyframe_idx, args.drift_thresh, first_frame.shape)
        _print_frame_log(rec, args.drift_thresh, first_frame.shape, sess.keyframe_idx)
        writer.write(_fit_frame(canvas, target_size))
        if args.show:
            cv2.imshow("track_video (q to quit)", canvas)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                return 0
        frame_idx = 1

        # 后续帧
        last_rec = rec
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = crop_black_borders(frame)

            if frame_idx % args.every == 0 or last_rec is None:
                last_rec = sess._process_subsequent(
                    f"{args.video}#frame{frame_idx}", frame, frame_idx
                )
                if last_rec.method == "failed":
                    fail += 1
                _print_frame_log(last_rec, args.drift_thresh, frame.shape, sess.keyframe_idx)
                if last_rec.method != "failed" and last_rec.H_0_to_cur:
                    H_0_cur = np.array(last_rec.H_0_to_cur, dtype=np.float64)
                    res = HomographyResult(H=H_0_cur, num_good=last_rec.num_matched,
                                           num_inliers=last_rec.num_inliers, ok=True)
                    report = drift.evaluate(res, frame.shape, drift_thresh_px=args.drift_thresh)
                    if report.alarm:
                        alarm += 1

            # 画帧
            canvas = frame.copy()
            draw_polygon(canvas, polygon, (160, 160, 160), 1)
            if last_rec.polygon_cur:
                draw_polygon(canvas, np.array(last_rec.polygon_cur), (0, 255, 0), 2)
            overlay_hud(canvas, last_rec, frame_idx, sess.keyframe_idx, args.drift_thresh, frame.shape)

            writer.write(_fit_frame(canvas, target_size))
            if args.show:
                cv2.imshow("track_video (q to quit)", canvas)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break

            frame_idx += 1
    finally:
        cap.release()
        writer.release()
        if args.show:
            cv2.destroyAllWindows()

    sess.save_manifest(out_dir / "session.json")
    print(f"\n完成：处理 {frame_idx} 帧，失败 {fail} 帧，告警 {alarm} 帧。")
    print(f"输出视频: {out_path}")
    print(f"清单: {out_dir / 'session.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
