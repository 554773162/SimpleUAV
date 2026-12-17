# 第三方来源与署名

## UAV-ON

- 官方项目：[UAV-ON](https://github.com/Kyaren/UAV_ON)。
- 引用版本：[`d7ccf795033a577549d12fae173c149ef38d08a7`](https://github.com/Kyaren/UAV_ON/tree/d7ccf795033a577549d12fae173c149ef38d08a7)。
- 本地目录：`third_party/UAV-ON/`。

保留的官方参考源码用于协议核对与离线评分，原作者署名、上游说明和代码原文均保留。导航策略与控制实现在`src/lightning_vln`。

## 纯图导航的可选依赖和移植

- [ConceptGraphs](https://github.com/concept-graphs/concept-graphs/blob/93277a02bd89171f8121e84203121cf7af9ebb5d/conceptgraph/slam/mapping.py) 的 `aggregate_similarities` 与逐检测匹配逻辑按 [MIT 许可](ConceptGraphs-LICENSE.txt) 移植到 `core/image_goal/mapping.py`。本仓库使用 NumPy、深度投影重叠及归一化颜色直方图，并在融合前检查分裂和多对一歧义。未引入原工程的全套推理与场景图依赖。
- [Segment Anything](https://github.com/facebookresearch/segment-anything/tree/dca509fe793f601edb92606367a655c15ac00fdf) 可选调用自动掩码生成器。请按[上游许可](https://github.com/facebookresearch/segment-anything/blob/dca509fe793f601edb92606367a655c15ac00fdf/LICENSE)使用代码及对应权重。
- [OpenCV 4.11](https://github.com/opencv/opencv/tree/4.11.0) 提供 SIFT、PnP、RANSAC、单应矩阵和位姿细化。Python 包固定为 `opencv-python-headless==4.11.0.86`。

## 主项目与外部资源

本项目的非第三方代码采用根目录的[MIT许可证](../LICENSE)，第三方文件不包含在该授权内。

模型权重、任务数据和UE场景包独立获取，来源见README，遵循各自的使用条款。
