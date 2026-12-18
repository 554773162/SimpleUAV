# 第三方来源与署名

## UAV-ON

- 官方项目：[UAV-ON](https://github.com/Kyaren/UAV_ON)。
- 引用版本：[`d7ccf795033a577549d12fae173c149ef38d08a7`](https://github.com/Kyaren/UAV_ON/tree/d7ccf795033a577549d12fae173c149ef38d08a7)。
- 本地目录：`third_party/UAV-ON/`。

保留的官方参考源码用于协议核对与离线评分，原作者署名、上游说明和代码原文均保留。导航策略与控制实现在`src/lightning_vln`。

## 纯图导航的可选依赖和移植

### SAM 与 ConceptGraphs 实例建图

`sam_conceptgraphs` 用 [Segment Anything](https://github.com/facebookresearch/segment-anything/tree/dca509fe793f601edb92606367a655c15ac00fdf) 的 `SamAutomaticMaskGenerator` 生成整图掩码。请按[上游许可](https://github.com/facebookresearch/segment-anything/blob/dca509fe793f601edb92606367a655c15ac00fdf/LICENSE)使用代码和权重。每路保留最多 32 个有深度支持的掩码，未覆盖像素不生成虚构的背景 ID。无模型的 `rgbd` 对照才使用本项目的颜色和深度连通分割。

[ConceptGraphs](https://github.com/concept-graphs/concept-graphs/tree/93277a02bd89171f8121e84203121cf7af9ebb5d) 固定在 `93277a02bd89171f8121e84203121cf7af9ebb5d`，保留[上游 MIT 许可](ConceptGraphs-LICENSE.txt)。见本地 [conceptgraphs.py](../src/lightning_vln/core/image_goal/conceptgraphs.py) 与 [mapping.py](../src/lightning_vln/core/image_goal/mapping.py)。

| 上游实现 | 本项目使用方式 |
|---|---|
| [utils/ious.py](https://github.com/concept-graphs/concept-graphs/blob/93277a02bd89171f8121e84203121cf7af9ebb5d/conceptgraph/utils/ious.py) | 直接使用 `mask_subtract_contained` 扣除外层掩码中所包含的前景掩码 |
| [slam/utils.py](https://github.com/concept-graphs/concept-graphs/blob/93277a02bd89171f8121e84203121cf7af9ebb5d/conceptgraph/slam/utils.py) | 移植 `compute_overlap_matrix_2set` 与 `merge_obj2_into_obj1`。用 NumPy 计算新检测点与旧点云的最近距离，按观测次数融合并归一化外观特征 |
| [slam/mapping.py](https://github.com/concept-graphs/concept-graphs/blob/93277a02bd89171f8121e84203121cf7af9ebb5d/conceptgraph/slam/mapping.py) | 移植余弦相似度、`sim_sum` 与逐检测匹配，沿用上游 README 示例的 `overlap` 和 1.2 匹配阈值。每路每个 ID 仅更新一次 |
| [utils/model_utils.py](https://github.com/concept-graphs/concept-graphs/blob/93277a02bd89171f8121e84203121cf7af9ebb5d/conceptgraph/utils/model_utils.py) | 可选移植 `compute_clip_features_batched` 的图像裁剪和批量编码部分，无类别标签和文本特征 |

无人机适配采用径向深度反投影、外扩轴对齐包围盒粗筛、随测距和采样率变化的点间距，以及本项目的遮挡与分裂处理。每个实例限 512 点。没有引入上游整套语义场景图、FAISS、Open3D 或 DBSCAN。

设置 `clip_checkpoint` 后调用 [OpenCLIP 2.32.0](https://github.com/mlfoundations/open_clip/tree/v2.32.0) 冻结的 ViT-H-14 图像编码器。使用本地可信权重，架构与 [ConceptGraphs 示例](https://github.com/concept-graphs/concept-graphs/blob/93277a02bd89171f8121e84203121cf7af9ebb5d/conceptgraph/scripts/generate_gsa_results.py) 对应。未配置时，外观特征采用 RGB 直方图。分割、点云关联与外观编码分别记录，实验比较时请区分后端与权重。

### 图像配准

- [OpenCV 4.11](https://github.com/opencv/opencv/tree/4.11.0) 提供 SIFT、PnP、RANSAC、单应矩阵和位姿细化。Python 包固定为 `opencv-python-headless==4.11.0.86`。

## 主项目与外部资源

本项目的非第三方代码采用根目录的[MIT许可证](../LICENSE)，第三方文件不包含在该授权内。

模型权重、任务数据和UE场景包独立获取，来源见README，遵循各自的使用条款。
