"""图片序列会话式跨帧跟踪。

在现有单应估计工具链上增加「有状态会话」：
  - 首帧自动标定（保存参考帧 + 特征 + 多边形）
  - 后续帧链式匹配：优先上一帧累积特征，失败回溯至首帧，首个通过门控即停
  - 全 ORB 失败 -> ECC 降级（参考帧=上一帧原图）
  - 特征累积：本帧特征 + 上一帧累积中不可见部分（ORB）/ 全部（ECC），坐标变换到本帧
  - 输出图递归拼接：warp 上一帧输出图 -> 画本帧 -> 画多边形 + 匹配特征点
  - JSON manifest 记录每帧路径/H/特征数/匹配数/重叠率等

H 约定：H 始终把「参考帧坐标 -> 当前帧坐标」。
  - H_ref_to_cur：本次匹配直接产出（matched ref -> cur）
  - H_0_to_cur = H_ref_to_cur @ H_0_to_ref（累积链，首帧 = I）
多边形投影始终用 H_0_to_cur，保证相对首次标注坐标系一致。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path

import cv2
import numpy as np

from . import calibration as calib_mod
from . import ecc as ecc_mod
from . import features as feats
from . import homography as hom_mod


@dataclass
class SessionConfig:
    """会话跟踪的全局配置。所有参数在会话创建时设定，运行中不变。

    匹配流程：关键帧匹配 → keyframe_reset 后链式匹配 → ECC 降级。
    每一步都需通过 _orb_confident 门控才算成功。
    """

    # ---- ORB 特征提取 ----
    nfeatures: int = 2000
    # ORB 检测的最大特征点数。越大越稳但越慢。
    # 作用：make_orb(nfeatures) 传给 cv2.ORB_create()。

    # ---- 匹配参数 ----
    ratio: float = 0.75
    # Lowe 比率测试阈值：m.distance < ratio * n.distance 才算好匹配。
    # 越小越严格（0.6=严格, 0.8=宽松）。作用：BFMatcher 筛选 good matches。
    ransac_thresh: float = 3.0
    # RANSAC 重投影误差阈值(px)。超过此值的匹配被视为外点。
    # 作用：cv2.findHomography(RANSAC, ransac_thresh)。
    min_matches: int = 4
    # 最少好匹配数。少于此数直接判失败，不尝试估 H。
    # 作用：DLT 解 8-DoF 单应至少需要 4 对点。

    # ---- ORB 门控阈值（_orb_confident 判定）----
    min_inliers: int = 40
    # RANSAC 内点数下限。内点 < 此值 → 匹配不可靠，不走 ORB 结果。
    # 作用：门控第 1 条，防止低质量 H 进入累积链。
    min_inlier_ratio: float = 0.5
    # 内点率 = 内点数 / 好匹配数。低于此值 → 匹配不可靠。
    # 作用：门控第 2 条，防止外点占比过高时强行用 H。
    max_reproj_err: float = 3.0
    # 平均重投影误差上限(px)。超过此值 → H 不精确，不走 ORB 结果。
    # 作用：门控第 3 条，防止 H 几何上不收敛。
    min_match_overlap: float = 0.1
    # 好匹配数 / max(本帧特征数, 参考帧特征数)。低于此值 → 两帧重叠不足，匹配不可靠。
    # 作用：门控第 4 条，防止两帧只有少量碰巧匹配的特征点就误判为可靠。
    #       取值参考：0.1=宽松(10%重叠即可), 0.3=中等, 0.5=严格。

    # ---- 关键帧机制 ----
    keyframe_min_overlap: float = 0.3
    # 关键帧匹配时，特征点交集/并集比 = 内点数 / min(本帧特征数, 关键帧特征数)。
    # 低于此值 → 当前帧与关键帧重叠不足，触发 keyframe_reset（当前帧成为新关键帧）。
    # 作用：决定何时切换关键帧。0.2=频繁切换, 0.5=保守少切换。

    # ---- 链式匹配 ----
    match_window: int = 20
    # 链式匹配回溯的最近帧数上限。关键帧失败 / keyframe_reset 后遍历最近 N 帧取内点最多者。
    # 作用：限制回溯范围，避免对太老的帧匹配（误差大）。

    # ---- ECC 降级 ----
    use_ecc: bool = True
    # 是否启用 ECC 降级。ORB 全失败时用 ECC（基于灰度，无需特征点）。
    ecc_min_cc: float = 0.6
    # ECC 相关系数下限。cc ∈ [-1,1]，低于此值 → ECC 也不可靠，判失败。
    # 作用：ECC 结果的置信度门控。0.5=宽松, 0.7=严格。

    # ---- 强制模式 ----
    force_ecc: bool = False
    # 强制所有帧走 ECC，跳过 ORB。用于测试或极低纹理场景。


@dataclass
class FrameRecord:
    index: int
    image_path: str
    method: str               # "calibrate" / "orb" / "ecc" / "failed"
    matched_ref_idx: int      # 匹配的参考帧索引；-1 for calibrate/failed
    num_features: int
    num_matched: int
    num_inliers: int
    overlap_ratio: float
    H_ref_to_cur: list        # 3x3 nested list（None -> []）
    H_0_to_cur: list
    polygon_cur: list         # Kx2
    feature_cache: str        # per-frame .npz 路径
    out_image: str            # 输出图路径

    @classmethod
    def failed(cls, index: int, image_path: str, num_features: int) -> "FrameRecord":
        return cls(index, image_path, "failed", -1, num_features, 0, 0,
                   0.0, [], [], [], "", "")


def _to_list(H: np.ndarray | None) -> list:
    return H.tolist() if H is not None else []


def _from_list(x: list) -> np.ndarray | None:
    return np.array(x, dtype=np.float64) if x else None


def crop_black_borders(frame: np.ndarray, thresh: int = 10) -> np.ndarray:
    """裁掉图片四周的黑色边框（常见于视频截图/letterbox）。

    用 thresh 判定像素是否为"黑"，取非黑区域的 bounding box 裁剪。
    若整图无黑边则原样返回。
    """
    if frame.ndim != 3:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    mask = np.any(frame > thresh, axis=2)
    if not mask.any():
        return frame
    ys, xs = np.where(mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    # 留 1px 安全边
    y0 = max(0, y0 - 1); x0 = max(0, x0 - 1)
    y1 = min(frame.shape[0], y1 + 1); x1 = min(frame.shape[1], x1 + 1)
    return frame[y0:y1, x0:x1].copy()


def _overlap_ratio(H_ref_cur: np.ndarray, cur_shape: tuple[int, int], ref_shape: tuple[int, int]) -> float:
    """warp 参考帧四角到当前帧画幅，求交集面积 / 当前画幅面积。"""
    rh, rw = ref_shape[:2]
    ch, cw = cur_shape[:2]
    corners = np.float32([[0, 0], [rw, 0], [rw, rh], [0, rh]]).reshape(-1, 1, 2)
    warped = cv2.perspectiveTransform(corners, H_ref_cur).reshape(-1, 2)
    ix0 = max(0.0, float(warped[:, 0].min()))
    ix1 = min(float(cw), float(warped[:, 0].max()))
    iy0 = max(0.0, float(warped[:, 1].min()))
    iy1 = min(float(ch), float(warped[:, 1].max()))
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    return float(inter / (cw * ch)) if cw * ch > 0 else 0.0


def _union_canvas_bounds(cur_shape: tuple[int, int], prev_shape: tuple[int, int], H_prev_cur: np.ndarray,
                         max_scale: float = 2.0):
    """计算本帧画幅 ∪ warp(上一帧输出) 的并集 bbox 与画布尺寸。

    画布尺寸上限为本帧画幅的 max_scale 倍（默认 2 倍），超出则裁剪——只拼接近邻历史，
    避免 H 病态/warp 四角飞远导致分配超大画布爆内存。
    """
    ch, cw = cur_shape[:2]
    cur_corners = np.float32([[0, 0], [cw, 0], [cw, ch], [0, ch]]).reshape(-1, 1, 2)
    ph, pw = prev_shape[:2]
    prev_corners = np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]]).reshape(-1, 1, 2)
    warped = cv2.perspectiveTransform(prev_corners, H_prev_cur).reshape(-1, 2)
    allpts = np.concatenate([cur_corners.reshape(-1, 2), warped], axis=0)
    min_x, min_y = float(allpts[:, 0].min()), float(allpts[:, 1].min())
    max_x, max_y = float(allpts[:, 0].max()), float(allpts[:, 1].max())
    # 画布上限：本帧尺寸的 max_scale 倍
    cap_w = int(round(cw * max_scale))
    cap_h = int(round(ch * max_scale))
    canvas_w = min(int(np.ceil(max_x - min_x)), cap_w)
    canvas_h = min(int(np.ceil(max_y - min_y)), cap_h)
    canvas_w = max(canvas_w, cw)
    canvas_h = max(canvas_h, ch)
    return canvas_w, canvas_h, min_x, min_y


class TrackSession:
    """图片序列会话跟踪器。"""

    def __init__(
        self,
        out_dir: str | Path,
        polygon: np.ndarray,
        config: SessionConfig | None = None,
    ):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.polygon = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
        self.cfg = config or SessionConfig()
        self.frames: list[FrameRecord] = []
        self._orb = feats.make_orb(self.cfg.nfeatures)
        self.keyframe_idx: int = 0          # 当前关键帧索引（初始为首帧）

    @classmethod
    def from_manifest(cls, path: str | Path) -> "TrackSession":
        """从已有 session.json 恢复会话（继续处理后续帧）。"""
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        cfg_dict = data.get("config", {})
        # 过滤掉 asdict 之外的多余键（健壮性）
        cfg = SessionConfig(**{k: v for k, v in cfg_dict.items() if k in SessionConfig.__dataclass_fields__})
        sess = cls(path.parent, data["polygon"], cfg)
        sess.keyframe_idx = int(data.get("keyframe_idx", 0))
        for f in data.get("frames", []):
            sess.frames.append(FrameRecord(**f))
        return sess

    # ---------- per-frame npz I/O ----------

    def _npz_path(self, idx: int) -> Path:
        return self.out_dir / f"frame_{idx:04d}.npz"

    def _out_path(self, idx: int) -> Path:
        return self.out_dir / f"frame_{idx:04d}.jpg"

    def _save_frame_npz(
        self, idx: int, image: np.ndarray, own_kp_arr: np.ndarray, own_des: np.ndarray,
        H0: np.ndarray, polygon_cur: np.ndarray,
    ) -> Path:
        path = self._npz_path(idx)
        np.savez_compressed(
            path,
            ref_frame=image,
            own_kp=own_kp_arr, own_des=own_des,
            H0_to_cur=H0, polygon_cur=polygon_cur,
        )
        return path

    def _load_npz(self, idx: int) -> dict:
        with np.load(self._npz_path(idx), allow_pickle=False) as d:
            return {k: d[k] for k in d.files}

    # ---------- 置信度门控 ----------

    def _orb_confident(self, res: hom_mod.HomographyResult,
                       n_feat_cur: int = 0, n_feat_ref: int = 0) -> bool:
        """ORB 匹配是否可靠的门控判定。

        4 条全部通过才算可靠：
          1. 内点数 ≥ min_inliers
          2. 内点率 ≥ min_inlier_ratio
          3. 重投影误差 ≤ max_reproj_err
          4. 好匹配数 / max(两帧特征数) ≥ min_match_overlap（防止低重叠误判）
        """
        if not (res.ok and res.H is not None
                and res.num_inliers >= self.cfg.min_inliers
                and res.inlier_ratio >= self.cfg.min_inlier_ratio
                and not np.isnan(res.reproj_err)
                and res.reproj_err <= self.cfg.max_reproj_err):
            return False
        # 好匹配 / 并集特征数
        if n_feat_cur > 0 and n_feat_ref > 0:
            denom = max(n_feat_cur, n_feat_ref)
            if res.num_good / denom < self.cfg.min_match_overlap:
                return False
        return True

    # ---------- 主流程 ----------

    def process_frame(self, image_path: str) -> FrameRecord:
        """处理一张图片，返回该帧记录。首帧标定，后续链式匹配。"""
        image_path = str(image_path)
        frame = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if frame is None:
            raise FileNotFoundError(f"读不到图片: {image_path}")
        frame = crop_black_borders(frame)
        idx = len(self.frames)
        if idx == 0:
            try:
                return self._process_first(image_path, frame)
            except ValueError as e:
                raise SystemExit(f"首帧标定失败：{e}") from e
        return self._process_subsequent(image_path, frame, idx)

    def _process_first(self, image_path: str, frame: np.ndarray) -> FrameRecord:
        """首帧：走 calibration.calibrate() 标准标定 + 存特征 + 画多边形。

        复用 calibrate() 的多边形校验（≥3 点）与低纹理警告（ORB 特征为 0 时不硬失败，
        后续帧走 ECC 降级），保证 track_pics.py 单脚本完整走完整个流程。
        """
        c = self.cfg
        calib = calib_mod.calibrate(frame, self.polygon, nfeatures=c.nfeatures)
        own_kp_arr = feats.keypoints_to_array(calib.keypoints)
        own_des = calib.descriptors

        # 累积集合 = 自身特征
        H0 = np.eye(3, dtype=np.float64)
        polygon_cur = self.polygon.copy()

        npz_path = self._save_frame_npz(0, frame, own_kp_arr, own_des, H0, polygon_cur)
        out_path = self._draw_output(idx=0, frame=frame, polygon_cur=polygon_cur,
                                     ref_polygon=self.polygon, inlier_pts=None,
                                     stitch_imgs=[], own_kp_arr=own_kp_arr)
        rec = FrameRecord(
            index=0, image_path=image_path, method="calibrate", matched_ref_idx=-1,
            num_features=int(len(own_kp_arr)), num_matched=0, num_inliers=0,
            overlap_ratio=1.0, H_ref_to_cur=_to_list(H0), H_0_to_cur=_to_list(H0),
            polygon_cur=polygon_cur.tolist(), feature_cache=str(npz_path), out_image=str(out_path),
        )
        self.frames.append(rec)
        return rec

    def _process_subsequent(self, image_path: str, frame: np.ndarray, idx: int) -> FrameRecord:
        """后续帧：关键帧匹配 → keyframe_reset 后链式匹配 → ECC 降级 + 拼接输出。

        匹配策略（非 force_ecc 时）：
          1. 优先与当前关键帧直接匹配估 H_key→cur
          2. 通过门控且特征点交集/并集比 ≥ 阈值 → 用此 H，不累积误差
          3. 交集/并集比 < 阈值 → 当前帧成为新关键帧（keyframe_reset）
          4. 关键帧匹配失败或 keyframe_reset → 回退链式匹配（最近 match_window 帧取内点最多）
          5. 链式也失败 → ECC 降级
          6. keyframe_reset 且链式+ECC 全失败 → 以当前帧为绝对新基准（H=I）
        force_ecc 时：跳过 ORB，直接 ECC（参考帧=上一帧）。
        """
        c = self.cfg
        orb = self._orb
        h, w = frame.shape[:2]

        # 本帧特征（检测一次）
        kp_cur, des_cur = feats.detect(orb, frame)
        own_kp_arr = feats.keypoints_to_array(kp_cur)
        own_des = des_cur if des_cur is not None else np.empty((0, 32), dtype=np.uint8)
        num_features = int(len(own_kp_arr))

        method = "orb"
        H_ref_cur: np.ndarray | None = None
        inlier_pts = None
        matched_ref_idx = -1
        best_res: hom_mod.HomographyResult | None = None
        last_res: hom_mod.HomographyResult | None = None

        if c.force_ecc:
            # 强制 ECC：跳过所有 ORB 匹配
            method = "forced_ecc"
        else:
            # 1) 关键帧直接匹配
            kf_data = self._load_npz(self.keyframe_idx)
            kf_kp = feats.keypoints_from_array(kf_data["own_kp"])
            kf_des = kf_data["own_des"]
            kf_res = hom_mod.match_features(kf_kp, kf_des, kp_cur, des_cur,
                                            ratio=c.ratio, ransac_thresh=c.ransac_thresh,
                                            min_matches=c.min_matches)
            if kf_res.num_inliers > 0:
                last_res = kf_res
            if self._orb_confident(kf_res, num_features, len(kf_kp)):
                # 特征点交集/并集比（内点 / min(本帧特征数, 关键帧特征数)）
                kf_nfeat = int(len(kf_kp))
                denom = max(1, min(num_features, kf_nfeat))
                kp_overlap = kf_res.num_inliers / denom
                if kp_overlap >= c.keyframe_min_overlap:
                    # 关键帧匹配成功，直接用（不累积误差）
                    best_res = kf_res
                    matched_ref_idx = self.keyframe_idx
                else:
                    # 重叠不足 → 当前帧成为新关键帧
                    self.keyframe_idx = idx
                    method = "keyframe_reset"

            # 2) 关键帧匹配失败或 keyframe_reset → 链式匹配回退
            if best_res is None:
                start = max(0, idx - c.match_window)
                for ref_idx in range(idx - 1, start - 1, -1):
                    if ref_idx == self.keyframe_idx:
                        continue  # 关键帧已试过（或刚被设为当前帧）
                    data = self._load_npz(ref_idx)
                    ref_kp = feats.keypoints_from_array(data["own_kp"])
                    ref_des = data["own_des"]
                    res = hom_mod.match_features(ref_kp, ref_des, kp_cur, des_cur,
                                                 ratio=c.ratio, ransac_thresh=c.ransac_thresh,
                                                 min_matches=c.min_matches)
                    if res.num_inliers > 0:
                        last_res = res
                    if self._orb_confident(res, num_features, len(ref_kp)) and (
                        best_res is None or res.num_inliers > best_res.num_inliers
                    ):
                        best_res, matched_ref_idx = res, ref_idx

        # 确定 H_ref_cur
        if best_res is not None:
            H_ref_cur = best_res.H
            inlier_pts = best_res.inlier_pts_cur
        elif method != "forced_ecc" and c.use_ecc:
            # ECC 降级（含 keyframe_reset 后链式也失败的情况）：
            # 参考帧 = 上一帧原图，init_H 取最后一次 ORB 粗解
            prev_idx = idx - 1
            prev_data = self._load_npz(prev_idx)
            prev_img = prev_data["ref_frame"]
            init_H = last_res.H if (last_res is not None and last_res.ok) else None
            H_ecc, cc = ecc_mod.estimate_ecc(prev_img, frame, init_H)
            if H_ecc is not None and cc >= c.ecc_min_cc:
                H_ref_cur = H_ecc
                method = f"ecc(cc={cc:.2f})"
                matched_ref_idx = prev_idx
            else:
                method = "failed"
        elif method == "forced_ecc":
            # 强制 ECC 模式
            prev_idx = idx - 1
            prev_data = self._load_npz(prev_idx)
            prev_img = prev_data["ref_frame"]
            init_H = last_res.H if (last_res is not None and last_res.ok) else None
            H_ecc, cc = ecc_mod.estimate_ecc(prev_img, frame, init_H)
            if H_ecc is not None and cc >= c.ecc_min_cc:
                H_ref_cur = H_ecc
                method = f"forced_ecc(cc={cc:.2f})"
                matched_ref_idx = prev_idx
            else:
                method = "failed"

        if H_ref_cur is None and method != "keyframe_reset":
            # 全失败
            rec = FrameRecord.failed(idx, image_path, num_features)
            self._save_frame_npz(idx, frame, own_kp_arr, own_des, np.eye(3), self.polygon.copy())
            self.frames.append(rec)
            return rec

        # H 累积链
        if best_res is not None and matched_ref_idx >= 0 and matched_ref_idx < len(self.frames):
            # 关键帧或链式匹配成功 → 正常累积
            H_0_ref = _from_list(self.frames[matched_ref_idx].H_0_to_cur)
            H_0_cur = H_ref_cur @ H_0_ref
            # 如果是 keyframe_reset 但链式匹配成功了，保留 keyframe_reset 标记
            # 但 H 来自链式匹配（更可靠），新关键帧仍生效供后续帧使用
        elif method == "keyframe_reset":
            # keyframe_reset 且链式也失败 → 用 ECC 从上一帧接力一步
            prev_idx = idx - 1
            prev_data = self._load_npz(prev_idx)
            prev_img = prev_data["ref_frame"]
            init_H = last_res.H if (last_res is not None and last_res.ok) else None
            H_step, cc = ecc_mod.estimate_ecc(prev_img, frame, init_H) if c.use_ecc else (None, 0)
            if H_step is not None and cc >= c.ecc_min_cc:
                H_0_prev = _from_list(self.frames[prev_idx].H_0_to_cur)
                H_0_cur = H_step @ H_0_prev
                H_ref_cur = H_step
                matched_ref_idx = prev_idx
                method = f"keyframe_reset(ecc={cc:.2f})"
            else:
                # 无法估计与上一帧的关系 → 以当前帧为绝对新基准
                H_0_cur = np.eye(3, dtype=np.float64)
                H_ref_cur = np.eye(3, dtype=np.float64)
                method = "keyframe_reset(absolute)"
        else:
            # ECC 降级成功 → 正常累积
            H_0_ref = _from_list(self.frames[matched_ref_idx].H_0_to_cur)
            H_0_cur = H_ref_cur @ H_0_ref

        # 多边形投影（用 H_0_to_cur，相对首次坐标系）
        polygon_cur = hom_mod.project_polygon(self.polygon, H_0_cur)

        # 重叠率（与匹配参考帧）
        ref_data = self._load_npz(matched_ref_idx)
        ref_shape = ref_data["ref_frame"].shape
        overlap = _overlap_ratio(H_ref_cur, frame.shape, ref_shape)

        # 拼接用 H：上一帧→当前帧、关键帧→当前帧（直接 warp 原图，无递归偏差）
        prev_idx = idx - 1
        H_0_prev = _from_list(self.frames[prev_idx].H_0_to_cur)
        if H_0_prev is None:
            H_prev_cur = H_ref_cur @ np.linalg.inv(H_0_ref)
        else:
            H_prev_cur = H_0_cur @ np.linalg.inv(H_0_prev)

        # 关键帧→当前帧
        H_0_kf = _from_list(self.frames[self.keyframe_idx].H_0_to_cur) if self.keyframe_idx < len(self.frames) else None
        if H_0_kf is not None and self.keyframe_idx != prev_idx:
            H_kf_cur = H_0_cur @ np.linalg.inv(H_0_kf)
        else:
            H_kf_cur = None  # 关键帧就是上一帧或不存在，不重复 warp

        npz_path = self._save_frame_npz(idx, frame, own_kp_arr, own_des, H_0_cur, polygon_cur)

        # 输出图：直接 warp 上一帧原图 + 关键帧原图（非递归，无累积偏差）
        prev_img_data = self._load_npz(prev_idx)
        prev_img = prev_img_data["ref_frame"]
        stitch_imgs: list[tuple[np.ndarray, np.ndarray]] = [(prev_img, H_prev_cur)]
        if H_kf_cur is not None and self.keyframe_idx != prev_idx:
            kf_img_data = self._load_npz(self.keyframe_idx)
            kf_img = kf_img_data["ref_frame"]
            stitch_imgs.append((kf_img, H_kf_cur))

        out_path = self._draw_output(idx=idx, frame=frame, polygon_cur=polygon_cur,
                                     ref_polygon=self.polygon, inlier_pts=inlier_pts,
                                     stitch_imgs=stitch_imgs, own_kp_arr=own_kp_arr)

        # 匹配数：ORB 成功取 best_res；ECC 降级取最后一次 ORB 尝试的统计（供日志参考）
        if best_res is not None:
            num_matched = int(best_res.num_good)
            num_inliers = int(best_res.num_inliers)
        elif last_res is not None:
            num_matched = int(last_res.num_good)
            num_inliers = int(last_res.num_inliers)
        else:
            num_matched = num_inliers = 0

        rec = FrameRecord(
            index=idx, image_path=image_path, method=method, matched_ref_idx=matched_ref_idx,
            num_features=num_features, num_matched=num_matched, num_inliers=num_inliers,
            overlap_ratio=overlap, H_ref_to_cur=_to_list(H_ref_cur), H_0_to_cur=_to_list(H_0_cur),
            polygon_cur=polygon_cur.tolist(), feature_cache=str(npz_path), out_image=str(out_path),
        )
        self.frames.append(rec)
        return rec

    # ---------- 输出图绘制 ----------

    def _draw_output(self, idx, frame, polygon_cur, ref_polygon, inlier_pts, stitch_imgs,
                     own_kp_arr=None) -> Path:
        """绘制本帧 + warp 历史帧原图 + 多边形 + 匹配特征点。

        非递归拼接：对每张历史帧原图分别用 H 直接 warp 到当前帧坐标系，无累积偏差。
        stitch_imgs: [(img, H_to_cur), ...]，按从近到远排序。
        本帧覆盖所有重叠区（最上层），历史帧只在非重叠区可见。
        """
        out_path = self._out_path(idx)

        if stitch_imgs:
            # 计算所有帧（本帧 + 各历史帧 warp 后）的并集 bounding box
            all_corners = [np.array([[0, 0], [frame.shape[1], 0],
                                      [frame.shape[1], frame.shape[0]], [0, frame.shape[0]]],
                                     dtype=np.float64)]
            for img, H in stitch_imgs:
                corners = np.array([[0, 0], [img.shape[1], 0],
                                    [img.shape[1], img.shape[0]], [0, img.shape[0]]],
                                   dtype=np.float64).reshape(-1, 1, 2)
                warped = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
                all_corners.append(warped)
            all_pts = np.vstack(all_corners)
            min_x, min_y = all_pts[:, 0].min(), all_pts[:, 1].min()
            max_x, max_y = all_pts[:, 0].max(), all_pts[:, 1].max()
            canvas_w = int(np.ceil(max_x - min_x))
            canvas_h = int(np.ceil(max_y - min_y))
            # 限制画布尺寸（防止病态 H）
            max_w = frame.shape[1] * 2
            max_h = frame.shape[0] * 2
            if canvas_w > max_w:
                canvas_w = max_w
            if canvas_h > max_h:
                canvas_h = max_h

            T = np.array([[1, 0, -min_x], [0, 1, -min_y], [0, 0, 1]], dtype=np.float64)
            canvas = np.full((canvas_h, canvas_w, 3), 128, dtype=frame.dtype)

            # 从远到近 warp（近的覆盖远的）
            for img, H in reversed(stitch_imgs):
                M = (T @ H).astype(np.float32)
                warped = cv2.warpPerspective(img, M, (canvas_w, canvas_h))
                mask = (np.any(img > 10, axis=2)).astype(np.uint8) * 255
                warped_mask = cv2.warpPerspective(mask, M, (canvas_w, canvas_h))
                m3 = cv2.merge([warped_mask, warped_mask, warped_mask])
                np.copyto(canvas, warped, where=m3.astype(bool))

            # 本帧覆盖重叠区（最上层）
            off_x, off_y = int(round(-min_x)), int(round(-min_y))
            fh, fw = frame.shape[:2]
            y0 = max(0, off_y); y1 = min(canvas_h, off_y + fh)
            x0 = max(0, off_x); x1 = min(canvas_w, off_x + fw)
            if y1 > y0 and x1 > x0:
                canvas[y0:y1, x0:x1] = frame[y0 - off_y:y1 - off_y, x0 - off_x:x1 - off_x]
            ox, oy = off_x, off_y
        else:
            canvas = frame.copy()
            ox, oy = 0, 0

        # 参考原位（灰）
        self._draw_poly(canvas, ref_polygon, (160, 160, 160), 1, ox, oy)
        # 跟随后（绿）
        self._draw_poly(canvas, polygon_cur, (0, 255, 0), 2, ox, oy)
        # 本帧所有 ORB 关键点（小蓝点）
        if own_kp_arr is not None and len(own_kp_arr) > 0:
            for p in own_kp_arr[:, :2]:
                cv2.circle(canvas, (int(round(p[0])) + ox, int(round(p[1])) + oy), 2, (255, 128, 0), -1)
        # 匹配特征点（绿点，叠加在蓝点上）
        if inlier_pts is not None:
            for p in inlier_pts.reshape(-1, 2):
                cv2.circle(canvas, (int(round(p[0])) + ox, int(round(p[1])) + oy), 3, (0, 255, 0), -1)

        cv2.imwrite(str(out_path), canvas)
        return out_path

    @staticmethod
    def _draw_poly(canvas, poly, color, thickness, ox, oy):
        pts = np.asarray(poly, dtype=np.float32).reshape(-1, 1, 2) + np.array([[[ox, oy]]], dtype=np.float32)
        cv2.polylines(canvas, [pts.astype(np.int32)], isClosed=True, color=color, thickness=thickness)

    # ---------- manifest ----------

    def save_manifest(self, path: str | Path | None = None) -> Path:
        path = Path(path) if path else self.out_dir / "session.json"
        data = {
            "polygon": self.polygon.tolist(),
            "config": asdict(self.cfg),
            "keyframe_idx": self.keyframe_idx,
            "frames": [asdict(f) for f in self.frames],
        }
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        return path
