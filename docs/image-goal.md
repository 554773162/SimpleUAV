# 单张参考图的无人机实例导航

本实验在一个已经启动的 AirSim 场景中运行。每个任务只给策略一张参考 RGB 图。无人机依据四路 RGB-D、实测相机位姿、视场角和执行反馈自主选择航点。控制服务在本机调用冻结的多模态模型，无需训练导航策略。

**先验证代码**。在仓库根目录使用 Python 3.12。以下回放使用合成观测和预设的模型回答，不需要 GPU、模型权重、场景或 API 密钥。

```bash
python -m pip install -r requirements/image-goal.txt
PYTHONPATH=src:scripts:tests python -B -m unittest discover -s tests -p 'test_image*.py' -v
```

可以先看三个回放。它们检验程序行为，不能用于估计模型准确率。

- [原生工具调用](../tests/test_image_functions.py) 模拟模型选择地图查询、证据检查、局部描述和定位，检查调用 ID、工具返回值与停止门控。
- [侧视核验](../tests/test_image_policy.py) 从正面单视角进入拟停位，检查侧移、航段中分裂、旧 ID 退役和再次拟停。
- [评分隔离](../tests/test_image_replay.py) 固定模型输出与观测，只改变离线标注点，检查评测是否影响模型输入。

## 1. 提供照片或任务清单

将 [image-goal.example.json](../configs/experiments/image-goal.example.json) 复制为 `configs/experiments/image-goal.local.json`。配置内的相对路径以配置文件所在目录为基准。

- **单张照片试飞**。删除 `dataset`，设置 `"goal_image": "/data/example.jpg"`。仿真器重置后使用场景默认出生位并按需起飞。没有标注点时仅输出过程和终态，不计算成功率。
- **按任务评分**。保留 `dataset`，改为任务清单的路径。一次实验只接受同一场景，`map_name` 必须与配置的 `scene` 相同。清单中的图片路径相对于清单文件。已有的纯语言任务需要配套的真实参考照片。

以下是一条说明格式的合成样例。实际运行时请填写同一场景的有效空中出生位、对应照片和标注点。

```json
[
  {
    "episode_id": "example-01",
    "map_name": "NYC_test",
    "goal_image": "photos/example-01.jpg",
    "start_pose": {
      "start_position": [0, 0, -8],
      "start_quaternionr": [0, 0, 0, 1]
    },
    "pose": [18, 4, -2]
  }
]
```

位置单位为米，使用 AirSim 世界 NED 坐标，依次为北、东、下。四元数按 xyzw 排列。出生点不再上调。每张图只接受一个目标标注点 `pose`。提供对应出生位的真实最短路径长度 `info.geodesic_distance` 后才计算 SPL。不要用欧氏距离代替最短路径。

加载参考图时按 EXIF 方向转正，并将像素重新编码为 JPEG。名称、文件路径、拍摄元数据、标注点、最短路径和数据集的类别描述均不进入模型请求。参考图内可见的文字仍是图像的一部分。使用远程模型时，参考图、现场图、局部裁剪、位置和轨迹摘要会发送给配置的服务。

## 2. 检查与冻结

```bash
python scripts/experiment.py image-check --config configs/experiments/image-goal.local.json
python scripts/experiment.py image-prepare --config configs/experiments/image-goal.local.json --output outputs/image-001
```

两步均在 CPU 上校验源码、配置、任务身份与图片可读性。检查结果包含工具协议、OpenCV 是否可用和当前分割后端。离线检查不连接模型服务，无法确认其支持哪些调用协议。准备过程写入全新目录，冻结控制代码和配置，并对外部任务、图片和可选 SAM 权重记录 SHA-256。运行前重新校验。外部模型服务与仿真场景的实际版本须由实验者记录，配置中的模型名不能保证服务端权重一致。

## 3. 启动仿真场景与模型服务

准备与 `scene` 对应的 UAV-ON 仿真场景和兼容 Chat Completions 的多图模型服务。根据服务能力在准备实验前选定调用协议。

| 配置项 `tool_mode` | 模型服务需要支持的接口 |
|---|---|
| `function_calling`（示例配置） | `tools`、`tool_choice="required"`、`parallel_tool_calls=false`、严格的参数声明和带调用 ID 的 `tool_calls`。工具结果用 `role=tool` 回传 |
| `json_schema`（省略字段时的默认值） | `response_format=json_schema`。返回单个动作对象，工具结果通过下一次输入的 `previous_result` 回传 |

两种模式都要求一次只返回一个动作。服务拒绝指定协议时不会自动切换。更换协议后重新执行 `image-check` 和 `image-prepare`，使用新的输出目录。

图片入口不会启动或终止这些外部服务。默认连接本机 30100 端口的 `Drone_1` 和 [本机模型接口](http://127.0.0.1:8000/v1)。如需鉴权，将密钥放入环境变量 `IMAGE_GOAL_API_KEY`，避免写进配置或提交记录。

可在独立终端用原项目的场景启动器加载已有场景。下面的路径、GPU 和服务名均需与本地资源一致。

```bash
PYTHONPATH=src python -m lightning_vln.adapters.uavon.scene \
  --script /data/NYC/NYC1950.sh --output outputs/scene-001 --port 30100 --gpu 0
```

使用现有配置生成器时，相机 0、1、2、3 分别为前、左、右、下。投影使用 `DepthPerspective` 的径向距离。RGB 与深度可以有不同分辨率，必须共视、宽高比一致且位姿与时间满足原采集器检查。不能直接替换成沿光轴的深度。

在单独的模型环境中，可沿用原项目的 [vLLM 依赖](../requirements/vllm.txt)。下面是基础启动示例。原生函数调用还取决于模型的对话模板、服务端工具解析器和配置。服务应能接受每个请求最多 13 张图，按场景复杂度留足上下文。模型名需匹配配置。

```bash
python -m vllm.entrypoints.openai.api_server --model /models/Qwen3-VL-8B-Instruct \
  --served-model-name qwen3vl8b --host 127.0.0.1 --port 8000
```

回到控制环境运行已冻结的实验。

```bash
python scripts/experiment.py image-run --output outputs/image-001
```

本入口按清单顺序运行，不覆盖已有 `results`，也不接续原文字实验。变更源码时先在源码仓库执行 `python scripts/experiment.py refresh-source`，再准备新的输出目录。请勿修改运行中的冻结副本。

## 4. 模型动作与程序约束

[函数声明](../src/lightning_vln/core/image_goal/functions.py)按阶段和实时地图生成。例如，整图对齐阶段只提供 `explore`、`match_view`、`align`。有观察候选时才提供 `observe`，其参数只有 `waypoint_id` 和 `reason`。模型不能覆盖候选坐标、调用任意 Python 函数或直接发送速度指令。[工具接口](../src/lightning_vln/core/image_goal/tools.py)和[决策逻辑](../src/lightning_vln/core/image_goal/agent.py)在本地校验动作、编号、参数、约束与飞行状态。

原生模式下，地图查询等中间动作的调用和结果按 ID 配对，仅回传本次决策中最近的一对。嵌套的实体描述或重新绑定请求使用独立上下文。飞行动作通过下一轮实测位姿和执行反馈闭环。并发调用、缺失调用 ID、未开放的函数、重复参数或过期航点不会执行。协议解析失败可以修正一次，原始响应保存在 `model.jsonl`。

| 动作 | 输入或返回 | 执行条件 |
|---|---|---|
| `explore`、`match_view`、`align` | 选择实拍相机，报告共视与估计方位差，给出世界航点及偏航角 | 首次共视自动开始建图。对齐之前不询问目标身份 |
| `bind`、`unresolved`、`reject`、`defer` | 报告参考图主体归属与外观证据，选择或暂缓 ID | 明确可见的矛盾才能拒绝。未知证据不等于矛盾 |
| `query_map`、`describe`、`localize` | 读取地图、读取某个 ID 的现场裁剪并更新标签、查询相对三维位置 | 描述工具不接收参考图，也不能授权停止 |
| `map_changes` | 读取累计建图帧数、现存 ID、最近 64 条带帧号的地图事件及截去的事件数 | 只读查询，建图按共视门控自动运行，查询不会重复融合 RGB-D |
| `inspect_evidence` | 传入非零地图 ID，返回观测状态、几何、证据缺口、最多四条证据记录和可能的观察建议 | 只为当前绑定返回停止阻断原因。尚未核验的 ID 维持未知，查询不会绑定或改变证据 |
| `recalibrate` | 重投影、重判归属，必要时尝试从当前各路观测恢复参考位姿 | 新一轮校准会清除旧的观察选项。绑定改变则撤销拟停位 |
| `plan_observation`、`observe` | 传入 ID 和观察需求，再从候选中复制 `waypoint_id` | 支持深度、遮挡、顶视、正视、尺度、重叠、核验。无深度区域可用 ID 0 指定假设位置，只作选点用 |
| `approach`、`reposition`、`propose_stop` | 绝对 NED 坐标和到达后的机头偏航角 | 进近和拟停须有有效绑定。短段预检和飞行中的实时深度保护始终生效 |
| `stop` | 由模型提出，程序复核 | 只在当前绑定、实际到达、新帧证据与距离检查通过时开放 |

默认 `decisions=100`，单航段上限 6 米。一次高层决策可做最多四轮工具查询或重判，最后选择一个执行动作。飞行控制周期不调用模型。进入建图阶段后，控制采样同步获取四路 RGB-D，在单独线程按顺序融合，航段制动后等待完成再做下一次决策。

- **对齐预算** `alignment_budget=6`。共视后仍未对齐时，回用已到达且模型估计方位偏差最小的共视帧，不把预测视点当成实拍帧。
- **校准**。参考图水平视场角先验 `ref_fov` 默认为对齐相机视场角。SIFT 双向匹配、径向测距和 PnP/RANSAC 通过内点、非共面和重投影误差检查后，才使用 `pnp` 重投影。弱配准用 `bridge` 转移有邻近匹配支撑的区域。没有可信变换时，`layout` 只标注实拍帧。原图坐标未知的条目保留 `bbox=null`，并注明对齐实拍框或当前相机框。原始参考照片不被覆盖。
- **拟停核验**。拟停必须实际到达并获取更新的四路观测。存在几何贴合风险且历史最大水平视差角小于 `min_baseline_deg=25` 时，有可行侧向候选就只允许从中选择。没有安全候选时只能重新选位或转向。观察位收益由已测表面投影估计，实际效果要靠新观测确认。
- **核验预算** `verification_budget=3`。抵达观察位或连续重拟停位计入预算。受阻的观察动作不会记为已到达。预算耗尽后放宽视角覆盖与结构稳定性条件，仍要求有效绑定、当前观测、外观与归属有支持、无明确冲突、拟停到达、估距合格和模型主动停止。总决策耗尽仍未停止按失败结算。

### 从证据缺口到下一步动作

本实现参考 [EviNav](https://openreview.net/pdf?id=PT2mFt0N68) 第 3.1、3.4、3.5 节、附录 B.2 表 8 和 C.3。原文输入为实例级语义目标，按候选保存有支持、未知、有明确矛盾三种证据状态，未解决条件引导后续观察。下一步观察建议本身不构成冲突证据，也不能独立授权停止。

本项目按单张未标注参考照片定义两个核验条件，分别是外观一致性 `appearance` 和参考图主体归属 `ownership`。整图对齐只用于寻找场景。背景相似不能单独确认主体。再次核验时，当前外观未知可保留同一 ID 先前支持的外观，区域归属每次重新判断。分裂出来的新 ID 不继承父实体的通过状态。两项条件、观察方向的选择规则和 5 米评测均为本项目的适配。

以一个未确定前后景归属的实例为例，模型可以按以下顺序调用工具。

1. 用 `map_changes` 查找航段中新出现或从旧 ID 分出的实体。用 `inspect_evidence` 查询其中一个现存 ID。
2. 若返回的 `evidence.gaps` 包含 `ownership`，且 `suggested_need` 为 `overlap`，模型可用 `plan_observation` 为该 ID 生成观察位。建议还会考虑当前是否可见、贴合风险、距离、预算和航点可行性。无建议不表示身份已确认。
3. 对照投影可见面积、视差、遮挡变化和航程，调用 `observe` 选定一个有效编号。航段中的图像和实测位姿自动进入建图。
4. 下一次决策重新校准并核验。若主体绑定发生变化，旧拟停位立即失效。模型需要为新实例重新选择进近航点和拟停位。

## 5. 建图后端与结果

默认后端用颜色、深度连通性产生无类别区域，结合投影重叠和颜色直方图做跨帧关联。每路每帧最多 32 个区域，局部地图最多 128 个实例，每个保留最多 512 点和 48 个不同相机位置。一个实体分裂后父 ID 退役，子实体分别积累证据。若同一个近处遮挡物把相似的旧表面隔开，且投影和相邻关系支持遮挡解释，则暂缓分裂，不把这次遮挡当成新的可见证据。未识别的类别保留 `unclassified`，由模型在识别或调用 `describe` 时补充。区域可能过分割、欠分割或在视角变化时丢失关联。

可选使用 [Segment Anything](https://github.com/facebookresearch/segment-anything/tree/dca509fe793f601edb92606367a655c15ac00fdf) 自动掩码。先在控制环境安装与硬件匹配的 PyTorch 和 torchvision，再安装固定版本。

```bash
python -m pip install 'git+https://github.com/facebookresearch/segment-anything.git@dca509fe793f601edb92606367a655c15ac00fdf'
```

将 `sam_checkpoint` 指向可信的本地 [ViT-B 权重](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth)，并按硬件设置 `sam_device`。SAM 对每路采样运行，需预留显存和处理时间。来源与许可见[第三方说明](third-party.md)。

每个回合在 `results/episode_XXXX/` 记录数据。

| 文件 | 可以检查的内容 |
|---|---|
| `tools.jsonl` | 两次门控、建图事件、校准模式、候选集合、旧新 ID、主动观察选项及停止阻断原因 |
| `calibration-*.jpg` | 对照日志中 `overlay_frame` 查看标记落在参考图还是实拍图 |
| `instance-map.json`、`instance-map.npz` | 建图后的终态摘要、证据历史、按 ID 保存的点云与特征。加载数组时用 `allow_pickle=False` |
| `model.jsonl`、`decisions.jsonl` | 模型输出、执行动作、实际反馈 |
| `observations.zip`、`motion.jsonl`、`trajectory.jsonl` | 决策帧 RGB-D、控制检查与实际轨迹。飞行中的每张图不逐张归档 |
| `summary.json`、`evaluation.json` | 回合终态和有标注任务的离线分数 |

汇总见 `results/summary.json`。成功要求全程无碰撞、主动停止且最终位置到指定标注点的三维欧氏距离不超过 5 米。在线估距用重建实体的包围盒中心，可能与标注点不同。OSR 沿用原评分器的决策终点采样规则。缺少任一任务的最短路径时汇总 SPL 为 null。详细协议见[评测说明](benchmarks.md)。

若要核查一次遗漏恢复，沿 `tools.jsonl` 中的 `map_update`、`calibration`、`binding` 和 `audit` 对照父子 ID、候选集和绑定。在没有离线实例标注时，ID 改变本身不能证明纠正成功。
