# track_pics 会话式跨帧跟踪 设计

日期：2026-06-25
状态：approved

## 目标

在现有单应估计工具链上，增加「图片序列会话跟踪」能力：
- 单张图片 track：首帧自动标定，后续帧链式匹配估 H，输出标注图与处理清单
- 批量 track_pics：输入一组图片按序处理，打印日志

## 核心机制

### 链式匹配（回溯到首帧即停）

后续帧 N 优先与上一帧 N-1 匹配；若 ORB 不可信，回溯 N-2 → N-3 → … → 0，**首个通过门控的即停**。
全失败则 ECC 降级（参考帧为上一帧原图，init_H 取最后一次 ORB 粗解）。

门控沿用 [tracker.py:82-88](../augmented_reality/tracker.py#L82-L88)：`num_inliers≥40 ∧ inlier_ratio≥0.5 ∧ reproj_err≤3px`；ECC 为 `cc≥0.6`。

### H 累积链

- `H_ref→cur`：本次匹配直接产出
- `H_0→cur = H_ref→cur @ H_0→ref`（首帧 `H_0→0 = I`）
- `H_prev→cur = H_0→cur @ inv(H_0→(N-1))`：用于拼接与特征坐标变换

多边形投影始终用 `H_0→cur`，保证相对首次标注坐标系一致。

### 特征累积（不设上限）

每帧保存 per-frame .npz（本帧 ORB kp/des）。累积特征集用于：
- 后续帧可加载任意历史帧的特征做匹配
- 累积集合 = 本帧特征 + 上一帧累积中「不在本帧可见范围」的特征（经 `H_prev→cur` 变换坐标，允许负值）
  - ORB 成功：仅追加不可见部分
  - ECC 成功：追加上一帧全部特征（变换后）

### 输出图（递归累积拼接）

画布为「本帧画幅 ∪ warp 后历史画幅」的并集 bounding box：
1. warp 上一帧**输出图** → 本帧坐标系（用 `H_prev→N`）
2. 历史内容（含更早帧的累积）落在画布上
3. 画本帧原图
4. 画投影多边形（绿色）+ 参考原位（灰色）
5. 画本帧匹配成功的特征点（小圆点）
6. 存 JPG

### 重叠率

warp 参考帧四角到当前帧画幅，求交集面积 / 当前画幅面积，记入 manifest。

## 数据结构

### FrameRecord（session.json 每条）

```python
{
    "index": 3,
    "image_path": "imgs/003.jpg",
    "method": "orb",              # "calibrate" / "orb" / "ecc" / "failed"
    "matched_ref_idx": 2,         # 匹配的参考帧索引；-1 for calibrate/failed
    "num_features": 1842,
    "num_matched": 156,
    "num_inliers": 132,
    "overlap_ratio": 0.78,
    "H_ref_to_cur": [[...]],      # 3x3
    "H_0_to_cur": [[...]],        # 3x3
    "polygon_cur": [[x,y],...],
    "feature_cache": "out/frame_003.npz",
    "out_image": "out/frame_003.jpg"
}
```

## 文件改动

| 文件 | 改动 |
|---|---|
| features.py / ecc.py / angles.py / drift.py / calibration.py | 不动 |
| homography.py | 抽取 `estimate_homography_from_features(kp_ref, des_ref, frame, ...)`，原 `estimate_homography` 变薄包装 |
| augmented_reality/session.py | 新建：TrackSession + FrameRecord |
| track.py | 接收多边形参数（--polygon/--polygon-file/--draw），首帧标定，后续帧调 session |
| track_pics.py | 新建：批量入口 |
| README.md | 补充 track_pics 用法与会话流程 |

## 用法

```
# 批量
uv run python track_pics.py imgs/ -o out/ --polygon "100,100 380,100 380,380 100,380"

# 单张（首帧标定）
uv run python track.py imgs/000.jpg -o out/ --polygon "100,100 380,100 380,380 100,380"

# 单张（后续帧，需已有 session）
uv run python track.py imgs/003.jpg -o out/ --session out/session.json
```

## 不做

- 不改 video 流（track_video.py 保持不变）
- 不引入学习型特征（仍是 v2 扩展点）
- 不限制累积特征规模
