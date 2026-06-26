"""单张图片 track：首帧自动标定，后续帧链式匹配估 H 并投影多边形。

用法：
  # 首帧（自动标定，需提供多边形）
  uv run python track.py imgs/000.jpg -o out/ --polygon "100,100 380,100 380,380 100,380"

  # 后续帧（接续已有 session）
  uv run python track.py imgs/003.jpg -o out/ --session out/session.json

输出：out/frame_XXXX.{npz,jpg} + out/session.json（每帧记录路径/H/特征数/匹配数等）。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from calibrate import _draw_polygon, _load_polygon_file, _parse_inline
from augmented_reality import angles, drift
from augmented_reality.session import FrameRecord, TrackSession, crop_black_borders


def _get_polygon(args, frame: np.ndarray) -> np.ndarray:
    if args.polygon_file:
        return _load_polygon_file(args.polygon_file)
    if args.polygon:
        return _parse_inline(args.polygon)
    if args.draw:
        return _draw_polygon(frame, max_display=args.max_display)
    print("需提供 --polygon-file / --polygon / --draw 之一（首帧标定）", file=sys.stderr)
    raise SystemExit(1)


def _print_log(rec: FrameRecord) -> None:
    tag = "失败" if rec.method == "failed" else ("告警" if False else "OK")
    print(f"[帧 {rec.index}] {tag}: method={rec.method} ref={rec.matched_ref_idx}")
    print(f"  图片: {rec.image_path}")
    if rec.method != "failed":
        print(f"  特征={rec.num_features} 匹配={rec.num_matched} 内点={rec.num_inliers} "
              f"重叠率={rec.overlap_ratio:.2f}")
        print(f"  输出图: {rec.out_image}")
    else:
        print(f"  特征={rec.num_features}（匹配失败，仅记录路径）")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="单张图片 track（首帧标定 / 后续帧接续会话）")
    ap.add_argument("current", help="当前帧图片")
    ap.add_argument("-o", "--out", default="out", help="输出目录（默认 out/）")
    ap.add_argument("--session", default=None, help="已有 session.json 路径（后续帧接续）")
    ap.add_argument("--polygon-file", help="多边形 JSON 文件 [[x,y],...]")
    ap.add_argument("--polygon", help='内联多边形 "x,y x,y ..."')
    ap.add_argument("--draw", action="store_true", help="交互画多边形")
    ap.add_argument("--max-display", type=int, default=1280, help="交互画窗口最长边像素上限")
    ap.add_argument("--drift-thresh", type=float, default=15.0, help="角位移告警阈值(px)")
    args = ap.parse_args(argv)

    frame = cv2.imread(args.current, cv2.IMREAD_COLOR)
    if frame is None:
        print(f"读不到当前帧: {args.current}", file=sys.stderr)
        return 1
    frame = crop_black_borders(frame)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 接续已有会话 or 新建会话（首帧标定）
    if args.session and Path(args.session).exists():
        sess = TrackSession.from_manifest(args.session)
        sess.out_dir = out_dir  # 允许输出目录变更
    else:
        polygon = _get_polygon(args, frame)
        sess = TrackSession(out_dir, polygon)

    rec = sess.process_frame(args.current)
    manifest = sess.save_manifest(out_dir / "session.json")
    _print_log(rec)

    # 附加：偏移告警 + 角度估计（仅成功帧，用 H_0_to_cur 相对首帧/标准位）
    if rec.method != "failed" and rec.H_0_to_cur:
        H_0_cur = np.array(rec.H_0_to_cur, dtype=np.float64)
        from augmented_reality.homography import HomographyResult
        res = HomographyResult(H=H_0_cur, num_good=rec.num_matched,
                               num_inliers=rec.num_inliers, ok=True)
        report = drift.evaluate(res, frame.shape, drift_thresh_px=args.drift_thresh)
        tag = "[告警]" if report.alarm else "正常"
        print(f"  [偏移] {tag}: {report.reason}")
        if report.ok:
            print(f"         最大角位移={report.max_disp_px:.1f}px 平均={report.mean_disp_px:.1f}px")
        ang = angles.estimate_angles(H_0_cur, frame.shape)
        if ang.focal_px:
            print(f"  [角度] pan={ang.pan_deg:+.2f}° tilt={ang.tilt_deg:+.2f}° "
                  f"roll={ang.roll_deg:+.2f}° (f≈{ang.focal_px:.0f}px)")
        else:
            print(f"  [角度] f 自标定失败 -> roll≈{ang.roll_simple_deg:+.2f}°（pan/tilt 不可分离）")
    print(f"  清单: {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
