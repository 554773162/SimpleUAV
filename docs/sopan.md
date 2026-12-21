# SOPAN 原任务实验

本分支依据 [SOPAN 论文 v1](https://arxiv.org/abs/2612.16723v1) 第 3、8、9、11 节独立实现 Full 的 Qwen 提议版本。未取得作者完整代码、服务快照或逐字对照后的模板，不能宣称与作者实现或指标等价。既有 Image-Goal 脚本和默认配置保持原样。

## 决策边界

| 环节 | 输入与输出 | 依据 |
| --- | --- | --- |
| 语义地图 | 冻结 C-RADIOv3-B 和 SigLIP2，512 像素方图、32×32 特征。按视角与距离条件融合到 1 米体素，每个条件只保留首次贡献，保存来源。目标名称和完整描述组成一个查询，另有六个环境查询 | §8.1、S1 |
| 几何地图 | 0.5 米栅格独立维护未知、空闲和占据。实测命中优先，连续更新时已占据格需要三次后续空闲观测才能清除 | §8.1 |
| 调查构造 | 环境线索关联已知自由边界。局部调查围绕实测支撑计算尺度和方位变化，用有界搜索返回完整或有进展的路径 | §8.1–8.2、S2–S7 |
| 选择 | 最多 2 个区域、3 个局部选项。文本选择器接收来源、预测、实测反馈和代价，只能选择本轮有效 ID 或弃权。越界响应报错，不从自由文本生成动作 | §11.1 |
| 物体处理 | 各路独立全图提议，SAM 2.1 分割、深度定位和跨视图关联。合格候选在 22 米内由独立接口看原图和裁剪。选择器理由和预期结果不参与确认 | §8.3、§11.2–3 |
| 执行 | 可执行的物体检查和进近优先，之后继续调查或选择任务。区域任务最多 6 个动作，局部最多 5 个动作和 3 段进展。实测反馈随原支撑保留。几何探索和高度调节用于没有更高优先级任务时 | §3、§8 |
| 停止 | 身份已确认，定位合格且无未决冲突，估计距离加定位及机体余量至多 18 米。外部判分单独读取标注 | §8.3、§9.1 |

使用原任务公开的 true_name、size、description。场景和出生位姿只用于调度。每个决策步同步更新四路 RGB-D，沿用 SimpleUAV 的米制径向深度，按射线换算光轴深度。搜索不随机采点。旋转、平移、升降、停止各占一次动作，合计最多 150 次。物理控制保留单独碰撞接口和出生碰撞判定。

## 使用

在源码根目录运行。Python 3.12、仓库基础依赖足够执行离线检查和几何回放。回放目录需含 observations.zip 和带 decision_observation 的 trajectory.jsonl。每行来自旧策略实测位姿，只重建几何和探测可达性，展示独立的首步建议。回放没有调用模型、执行新航线或评分。

```bash
python scripts/sopan.py check
python scripts/sopan.py sample
python scripts/sopan.py replay "$EPISODE" --limit 2
PYTHONPATH=src:scripts:tests python -B -m unittest discover -s tests -p 'test_sopan*' -q
```

在线运行使用原始 [UAV-ON valset](https://huggingface.co/datasets/Kyaren/UAV-ON-dataset) 各场景 JSON、已运行的相应 AirSim 测试场景、可信的 [NVlabs/RADIO](https://github.com/NVlabs/RADIO) 本地检出及 C-RADIOv3-B 权重、SigLIP2 对应缓存、[SAM 2.1](https://github.com/facebookresearch/sam2) 配置和匹配权重。按两项目要求配置兼容的 PyTorch、torchvision、timm、einops、transformers、sentencepiece 和 sam2。模型服务需要支持 qwen3.8-flash、视觉输入、严格 JSON Schema 和关闭思考。SOPAN_API_KEY 从环境读取。运行时会向指定服务发送公开任务文本、实拍以及裁剪图。请在自己有权使用的仿真场景运行，run 会复位并控制当前 AirSim 实例。

准备阶段显式选择模板来源。使用 --prompts 指向本地 JSON 对象，五个键 select、verify、propose、describe、terrain 分别放入附录 11.1 至 11.5 的系统文本，程序记录摘要但无法认证文本来源。使用 --reworded-prompts 则明确选择独立改写的五份模板。校验纠错文本由本项目实现。只有公开尺寸提供米制依据时，用 --extents 指向以公开 size 原字符串为键、米制边界余量为值的 JSON。缺省不会从大小类别编造米数，使用实测边界。

```bash
python scripts/sopan.py prepare --valset "$VALSET" --subset s3 --prompts "$PROMPTS" --output "$OUT"
python scripts/sopan.py run --output "$OUT" --scene Barnyard_test --episode 3 \
  --base-url "$QWEN_BASE_URL" --radio-repo "$RADIO_REPO" --radio-checkpoint "$RADIO_CKPT" \
  --sam-config "$SAM_CONFIG" --sam-checkpoint "$SAM_CKPT"
python scripts/sopan.py summary --output "$OUT"
```

模型地址带 /v1。省略 --episode 会运行当前场景选中的所有任务，切换场景后再用同一目录运行对应场景。串行运行，已结算任务跳过，已有残缺任务拒绝覆盖。修改源码后先执行 python scripts/experiment.py refresh-source，然后准备新目录。目录记录代码和模型输入摘要、计划、逐动作 trace.jsonl、实际轨迹 positions.json 和结果 result.json。每次飞行前校验源文件、任务、模板和权重摘要。

full 使用推荐的 10 个场景共 733 条。s3 按表 S2 顺序、数字排序及单个种子 42 生成器抽取 200 条，check 逐项生成并对照表 S3 的编号摘要。Barnyard 0 不在 s3 中。汇总只在分母齐全后报告百分数 SR、OSR、SPL 和米制 NE。无碰撞且主动停止在 20 米内含边界计成功。OSR 在全部物理轨迹采样上用严格小于 20 米判定。零路径的 SPL 为零。与仓库原有按决策端点评估的设置分开记录。

## 复现差异与待验证项

- 实现约定包括出生点八方位扇区、最早来源的 1 米与 45 度量化、组件均值排序、特征块中心取深度、相机保持方向或朝向支撑、等角排列的搜索引导点。局部与区域按论文规定的数量和搜索预算构造。
- 论文未完整给出对象深度层、跨视角余量、平面拟合、采样和控制器实现。本项目采用中央深度层、当前观测与跨视角偏差、机身半对角线余量、径向进近及连通面拟合，具体条件见 objects.py 和 height.py。独立语义调查保持高度。
- 实测可达性要求中心线在已知空闲格中，并对障碍做机体膨胀检查。控制器使用半格和 5 度到达容差。兜底按可达距离选前沿，没有可执行前沿时最多原地查看一周，随后记录 unresolved。未提供外部真值触发的脱困或停止。
- 真实权重接口、模型输出、在线执行、总体指标需要在具备资源的主机上验证。CPU 单测中的固定特征和响应仅作协议验证。
