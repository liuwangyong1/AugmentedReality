"""批量图片 track：按文件名顺序逐帧调用会话跟踪，打印日志。

用法：
  # 目录输入（按名排序）；无多边形参数时首帧自动进入交互画标注
  uv run python track_pics.py imgs/ -o out/

  # 已有多边形坐标时直接用（跳过交互画）
  uv run python track_pics.py imgs/ -o out/ --polygon "100,100 380,100 380,380 100,380"

  # 接续已有会话
  uv run python track_pics.py imgs/ --session out/session.json -o out/

首帧若会话已存在则接续；否则用 --polygon-file/--polygon 指定多边形，
或无参数时默认进入交互画标注。后续帧链式匹配估 H。
每帧打印：帧号、方法、匹配参考帧、特征/匹配/内点数、重叠率、偏移/角度、告警。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from calibrate import _draw_polygon, _load_polygon_file, _parse_inline
from augmented_reality import angles, drift
from augmented_reality.session import FrameRecord, SessionConfig, TrackSession, crop_black_borders

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _expand_inputs(specs: list[str]) -> list[str]:
    """展开目录为按名排序的图片文件列表。"""
    out: list[str] = []
    for s in specs:
        p = Path(s)
        if p.is_dir():
            out.extend(sorted(str(f) for f in p.iterdir()
                              if f.suffix.lower() in IMG_EXTS and f.is_file()))
        elif p.is_file():
            out.append(str(p))
        else:
            print(f"警告：跳过不存在的路径 {s}", file=sys.stderr)
    return out


def _get_polygon(args, frame: np.ndarray) -> np.ndarray:
    """获取多边形。无任何多边形参数时，默认进入交互画标注（首帧）。"""
    if args.polygon_file:
        return _load_polygon_file(args.polygon_file)
    if args.polygon:
        return _parse_inline(args.polygon)
    # 无参数 -> 默认交互画（与 calibrate.py --draw 一致）
    print("未提供多边形参数，首帧将进入交互画标注（左键加点，回车/右键完成，Esc 取消）")
    return _draw_polygon(frame, max_display=args.max_display)


def _print_frame_log(rec: FrameRecord, drift_thresh: float, frame_shape, keyframe_idx: int) -> None:
    status = "失败" if rec.method == "failed" else "OK"
    print(f"[帧 {rec.index:04d}] {status} method={rec.method} ref={rec.matched_ref_idx} "
          f"keyframe={keyframe_idx}")
    print(f"  图片: {rec.image_path}")
    if rec.method == "failed":
        print(f"  特征={rec.num_features}（匹配失败，仅记录路径）")
        return
    print(f"  特征={rec.num_features} 匹配={rec.num_matched} 内点={rec.num_inliers} "
          f"重叠率={rec.overlap_ratio:.2f}")
    # 偏移 + 角度（用 H_0_to_cur：相对首帧/标准位的累积位移）
    if rec.H_0_to_cur:
        from augmented_reality.homography import HomographyResult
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
    print(f"  输出图: {rec.out_image}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="批量图片 track（会话式跨帧跟踪）")
    ap.add_argument("inputs", nargs="+", help="图片文件或目录（目录按名排序）")
    ap.add_argument("-o", "--out", default="out", help="输出目录（默认 out/）")
    ap.add_argument("--session", default=None, help="已有 session.json 路径（接续）")
    ap.add_argument("--polygon-file", help="多边形 JSON 文件 [[x,y],...]（可选，无则首帧交互画）")
    ap.add_argument("--polygon", help='内联多边形 "x,y x,y ..."（可选，无则首帧交互画）')
    ap.add_argument("--draw", action="store_true", help="强制交互画多边形（默认行为，保留兼容）")
    ap.add_argument("--max-display", type=int, default=1280, help="交互画窗口最长边像素上限")
    ap.add_argument("--drift-thresh", type=float, default=15.0, help="角位移告警阈值(px)")
    ap.add_argument("--force-ecc", action="store_true", help="强制所有帧走 ECC（跳过 ORB）")
    ap.add_argument("--keyframe-overlap", type=float, default=0.3, help="关键帧特征点交集/并集比阈值，低于则更新关键帧")
    args = ap.parse_args(argv)

    imgs = _expand_inputs(args.inputs)
    if not imgs:
        print("没有找到任何图片", file=sys.stderr)
        return 1
    print(f"待处理 {len(imgs)} 张图片")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 会话：接续 or 新建
    cfg = SessionConfig(force_ecc=args.force_ecc, keyframe_min_overlap=args.keyframe_overlap)
    if args.session and Path(args.session).exists():
        sess = TrackSession.from_manifest(args.session)
        sess.out_dir = out_dir
        sess.cfg = cfg
    else:
        first = cv2.imread(imgs[0], cv2.IMREAD_COLOR)
        if first is None:
            print(f"读不到首帧: {imgs[0]}", file=sys.stderr)
            return 1
        first = crop_black_borders(first)
        polygon = _get_polygon(args, first)
        sess = TrackSession(out_dir, polygon, config=cfg)

    fail = 0
    alarm = 0
    for path in imgs:
        frame = cv2.imread(path, cv2.IMREAD_COLOR)
        if frame is None:
            print(f"[跳过] 读不到图片: {path}", file=sys.stderr)
            continue
        rec = sess.process_frame(path)
        if rec.method == "failed":
            fail += 1
        _print_frame_log(rec, args.drift_thresh, frame.shape, sess.keyframe_idx)
        # 偏移告警计数
        if rec.method != "failed" and rec.H_0_to_cur:
            from augmented_reality.homography import HomographyResult
            H_0_cur = np.array(rec.H_0_to_cur, dtype=np.float64)
            res = HomographyResult(H=H_0_cur, num_good=rec.num_matched,
                                   num_inliers=rec.num_inliers, ok=True)
            report = drift.evaluate(res, frame.shape, drift_thresh_px=args.drift_thresh)
            if report.alarm:
                alarm += 1
        sess.save_manifest(out_dir / "session.json")

    manifest = sess.save_manifest(out_dir / "session.json")
    print(f"\n完成：共 {len(imgs)} 张，失败 {fail} 张，告警 {alarm} 帧。")
    print(f"清单: {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
