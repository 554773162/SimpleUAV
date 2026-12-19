# 单张参考图的无人机实例导航

只验证整图取景时使用[独立 Stage 1 实验](stage1.md)。下文的 `viewpoint_only` 仍会在取景后调用原始导航控制器，使用实例导航协议。

本实验在一个已经启动的 AirSim 场景中运行。每个任务只给策略一张参考 RGB 图。无人机依据四路 RGB-D、实测相机位姿、视场角和执行反馈自主选择航点。控制服务调用冻结的多模态模型，无需训练导航策略。

**先验证代码**。在仓库根目录使用 Python 3.12。以下回放使用合成观测和预设的模型回答，不需要 GPU、模型权重、场景或 API 密钥。

```bash
python -m pip install -r requirements/image-goal.txt
PYTHONPATH=src:scripts:tests python -B -m unittest discover -s tests -p 'test_image*.py' -v
```

可以先看五个回放。它们检验程序行为，不能用于估计模型准确率。

- [原生工具调用](../tests/test_image_functions.py) 模拟模型选择地图查询、证据检查、局部描述和定位，检查调用 ID、工具返回值与停止门控。
- [侧视核验](../tests/test_image_policy.py) 分别覆盖原地确认、主动侧移、航段中分裂、旧 ID 退役和再次拟停。
- [取景与脱困](../tests/test_image_scene_progress.py) 覆盖单项共视、跨相机分散、取景恢复、历史回填、无安全航点时转向与失败退出。
- [完整对照](../tests/test_image_end_to_end.py) 在同一合成任务上跑通 11 组配置、结算与复核，检查对齐前短暂出现的实体能否保留到重判阶段。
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

## 2. 选择建图后端，检查与冻结

示例采用 `"mapping_backend": "sam_conceptgraphs"`。先安装与硬件匹配的 PyTorch、torchvision，再安装固定版本的 SAM。

```bash
python -m pip install 'git+https://github.com/facebookresearch/segment-anything.git@dca509fe793f601edb92606367a655c15ac00fdf'
```

- 设置 `sam_checkpoint` 为可信的本地 [SAM ViT-B 权重](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth)，按硬件设置 `sam_device`。显式选择该后端而缺少权重或依赖时，检查会报错。
- 默认 `clip_checkpoint=null` 使用颜色直方图。若需冻结的 ViT-H-14 图像特征，请执行 `python -m pip install -r requirements/image-goal-openclip.txt` 并指定本地 OpenCLIP 权重文件。
- 无权重对照使用 `"mapping_backend": "rgbd"`，两项权重都设为 `null`。仅此路径使用本地颜色与深度连通分割。旧配置若省略后端，则按是否配置 SAM 权重推断。删除旧的 `min_baseline_deg` 再准备新目录。
- 两种路径均沿用实测相机位姿和径向深度。SAM 需要处理四路观测，请为建图预留显存和处理时间。

### 检查与冻结

```bash
python scripts/experiment.py image-check --config configs/experiments/image-goal.local.json
python scripts/experiment.py image-prepare --config configs/experiments/image-goal.local.json --output outputs/image-001
```

两步均在 CPU 上校验源码、配置、任务身份与图片可读性。检查结果包含分阶段实际使用的传输协议 `transports`、OpenCV 是否可用和当前分割后端。离线检查不连接模型服务，无法确认其支持哪些调用协议。准备过程写入全新目录，冻结控制代码和配置，并对外部任务、图片和已配置的模型权重记录 SHA-256。运行前重新校验。外部模型服务与仿真场景的实际版本须由实验者记录，配置中的模型名不能保证服务端权重一致。

## 3. 启动仿真场景与模型服务

准备与 `scene` 对应的 UAV-ON 仿真场景和兼容 Chat Completions 的多图模型服务。根据服务能力在准备实验前选定调用协议。

| 配置项 `tool_mode` | 模型服务需要支持的接口 |
|---|---|
| `function_calling`（示例配置） | `tools`、`tool_choice="required"`、`parallel_tool_calls=false`、严格的参数声明和带调用 ID 的 `tool_calls`。工具结果用 `role=tool` 回传 |
| `json_schema`（省略字段时的默认值） | `response_format=json_schema`。返回单个动作对象，工具结果通过下一次输入的 `previous_result` 回传 |

完整方法默认使用 `variant=full`。两种模式都要求一次只返回一个动作。服务拒绝指定协议时不会自动切换。更换协议后重新执行 `image-check` 和 `image-prepare`，使用新的输出目录。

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

## 4. 模型动作与拟停位

[模型接口](../src/lightning_vln/core/image_goal/tools.py)和[函数声明](../src/lightning_vln/core/image_goal/functions.py)共用同一套动作。每次选择航点只需提供本轮实拍图上的 W 编号和简短依据。程序根据相机深度与位姿计算世界坐标，执行时沿用 SimpleUAV 的短段飞行和实时避障。模型不生成航点坐标、方位偏差或偏航角。

| 阶段 | 模型动作 | 执行结果 |
|---|---|---|
| 整图对齐 | `explore`、`match_view` | 分别用于寻找场景、调整取景，选一个 W 标记移动 |
| 整图对齐 | `scan` | 原地转向一次，下一轮用四路新实拍重新判断布局 |
| 整图对齐 | `align` | 确认同一实拍已恢复参考布局，开始参考图判读 |
| 实例导航 | `approach` | 靠近当前绑定实例。距离远、外观细节不足时仍可进近 |
| 实例导航 | `observe` | 选择可见位置换视角。还没有绑定时也能选择当前方向 |
| 实例导航 | `stop` | 第一次通过检查后原地重看，第二次确认才结束 |

[实拍标记](../src/lightning_vln/core/image_goal/marks.py)只在前、左、右、下四路图像的副本上绘制。每条射线只给一个通过通行预检的航点，无法投影到当前画面、被遮挡或无法画出标签的点不进入可选列表。W 标记代表可飞到的空间位置。飞抵后直接采集四路观测。图中没有额外的朝向选择。参考照片及建图所用的原始 RGB 不修改。

原生模式下，模型调用 `approach` 或 `observe` 时传入 `waypoint_id` 和 `reason`，调用 `stop` 只传 `reason`。JSON 模式下实例导航统一返回 `action`、`id`、`waypoint_id`、`reason`，非查询动作的 `id` 可填 0，停止时航点编号填空串。新一帧、重新规划或重新绑定后，旧编号失效。

### 取景范围和两道门控

`image_goal_framing_v6` 在整图阶段通常有两次模型调用，共用一个决策步。先用 `image_goal_layout` 判读参考照片和未标记四路实拍，原生工具名为 `report_layout`。程序依据判读结果生成本轮可执行标记，再用 `image_goal_scene` 选择动作。无可见航点而需要原地转身、或已达调整预算并直接回用历史共视帧时，省略第二次调用。

| 布局报告字段 | 程序如何使用 |
|---|---|
| `ref_elements` | 2 至 4 个不同参照，逐项报告名称、前中后景和左中右位置。道路、边界和背景结构也可作为参照。`ref_bbox` 给出参考照片中的可见边界，无法框定填 `[]` |
| `observed_element_camera_map` | 每个参照均有同名记录。列出当前能确认它的相机与所见证据。未确认时相机列表为空。`bbox` 对应首个相机，两个框均为各自图像上的 0–1000 归一化 xyxy。仅在能确认两个框覆盖同一完整物理跨度时，将 `scale_axis` 填为 `height` 或 `width`，其他情况填 `none` |
| `relative_azimuth_and_scale` | `unseen`、`too_far`、`side_or_above`、`too_close`、`partial` 或 `aligned`。只判断取景状态，不要求估计角度 |
| `layout_comparison` | 说明前后遮挡、相对方位和取景范围的差异 |
| `view`、`prefer_current` | 选择当前最适合比较的相机，判断是否替换已有的最佳共视帧 |

**共视门控**由程序从相机对应表推导。任一参照有当前相机和非空可见依据就能开启，即使只看到侧面、顶部，或整体尺度仍被判作 `unseen`。程序能校验结构和字段一致性，实际对应是否正确仍依赖模型。首次共视后持续建图，暂时失去参照也不会退回普通探索。无深度时可以先开启建图，未测到的地标不会被赋予虚构的三维坐标。

**对齐门控**需要模型判断布局为 `aligned`，至少两个已确认参照在所选实拍中共同出现，且该相机覆盖全部已确认项。满足要求才开放 `align`。若至少两个已确认项的相机集合没有共同成员，记为 `fragmented`。这只说明多个参照没有同框，不能单凭这一点判定已飞到两个结构之间。调整预算耗尽时回用历史实拍，并单列 `alignment_fallback`。

### 主动原地转向

整图还未对齐且有可选航点时，模型也可选择 `scan`。它只需给出理由，JSON 接口的 `waypoint_id` 留空。空间工具根据现场框边缘、相机视场角和实际姿态计算各参照在水平方向上的最短覆盖弧。若前视相机能容纳这段弧且需要转向，`scan_purpose=joint_frame` 表示转向弧的中间。例如两个参照分别位于前视图右缘和右视图左缘时，可尝试让两者同时出现在前视图中。无法计算、水平视场装不下或已经居中时，`rear` 表示补看后方。

一次 `scan` 只转到一个朝向，制动后重新获取四路实拍。它消耗一次相应阶段的决策预算，距离上次扫描位置未超过到达容差时不重复开放。转向本身不触发对齐，也无法增加观察距离。若参照仍然分散或过近，模型可在下一步选择拉远。航点耗尽时的自动转向 `recovery_turn` 单独计数。

### 参考图尺度与绕行距离

[尺度工具](../src/lightning_vln/core/image_goal/scale.py)在已确认的同名参照中优先尝试当前选定相机。模型负责判断可比边界，程序从现场框中心的实测径向深度和相机射线求光轴深度 $Z_{now}$。假设对应跨度的投影方向相近、像素为正方形，设像素跨度为 $p$、图宽为 $w$、水平视场角为 $\alpha$，则

$$
f = \frac{w}{2\tan(\alpha/2)}, \qquad
Z_{ref} \approx Z_{now}\frac{p_{now}/f_{now}}{p_{ref}/f_{ref}} .
$$

高度跨度按各自图高换算为像素。参考图采用配置中的水平视场角 `ref_fov`（度），留空时以当前相机视场角为先验。保持高度和相机相对朝向，记 $R$ 为无人机到参照点的当前水平距离，$c$ 为相机光轴的水平分量与指向参照的水平单位向量的点积。候选水平半径为 $R+(Z_{ref}-Z_{now})/c$。例如正对地标、同焦距、相机与机体中心重合时，实拍跨度为参考图的两倍，当前深度为 12 米，则尝试向 24 米水平半径调整。每个航段仍受步长和通行条件限制。

该估计仅用于取景，不确定最终目标身份或真实拍摄位置。边界截断、跨度不可比、侧上方视角、中心深度无效等情况退回布局判读。跨相机分散或已判过近时不采用缩小半径的估计。日志中 `radius_interval_m` 只计入像素和归一化坐标取整误差，未覆盖框选、遮挡或焦距先验误差。当前半径落在区间内则维持原尺度。

模型读取 `scale_hint` 中的定性方向 `widen`、`hold`、`closer`，缺少证据时为 `unavailable`。若已能将当前参照与多机位观测的点云关联，空间工具还会尝试把它投影到候选位置，把相对参考图的大小写入 `mark_effects` 的 `projected_size`。该虚拟相机随绕行转动，无法保证实际到达后的可见性。每轮重新测量，模型始终从可见标记中选点。

**候选与选择**。首次共视前的平移动作为 `explore`，在当前可见方向上优先尝试较长的安全航段。共视后平移动作切换为 `match_view`。空间模块用实测地标表面点构造短段，`mark_effects` 列出每个编号的预期用途，选择权留给模型。标记经过当前图像投影、深度通行预检和航段中的实时检查。

| 标记类型 | 取景用途 |
|---|---|
| `orbit` | 使用短弦左右绕行，有可用尺度时同时向估计半径调整，否则保持对实测参照的水平距离 |
| `reframe` | 拉远或斜向升高。过近或跨相机分散时优先生成，不提供继续贴近的 `closer` |
| `closer` | 在共同取景过远时缩短距离，让空间细节更清晰 |
| `parallax` | 缺失可用地标深度时侧移，比较不同位置的实拍关系 |
| `backtrack`、`ascent` | 脱困时沿仍可通行的实际来路回退，或沿当前相机看得见的通道斜向爬升 |

### 历史、预算与脱困

- `scene_window` 默认 20，包含当前决策帧。每个决策位置缓存四路原始 RGB-D、位姿与时间戳。共视前只缓存决策帧，建图开启后还融合航段中的控制帧。`late_mapping` 明确跳过此前缓存，不污染消融。
- 取景时使用近期与较早的实拍、最佳共视照片、执行状态、实际位移和每路相机的模型对应数量。每次请求最多 13 张图。旧 `reason` 保留在日志中，取景提示不回填旧理由或前轮预测的地标名称。
- `search_budget` 默认 6，约束共视前的连续探索。用尽后重规划脱困标记，不伪造共视或对齐。`alignment_budget` 默认 6，从首次共视起约束取景调整。新设置需重新准备输出目录。
- 失败方向只在原位置附近屏蔽接下来三轮。连续受阻两轮或可选标记少于两个时，清除历史屏蔽并重新做深度预检。若没有安全平移选项或连续尝试仍无法推进，底层仅转向来路或盲区，下一轮重取四路图像。上方没有相机，不执行无深度覆盖的垂直盲升。
- 无进展期间最多尝试两次自动脱困转向。仍不可行时，有共视记录则用已到达的最佳实拍进入下一阶段，始终没有共视则以 `scene_stalled` 失败退出。连续三轮布局或动作无效也会失败退出。退出不会写入成功停止。

### 查询与证据

一次高层决策允许先做最多四次查询或重判。查询不会飞行。工具通过调用 ID 回传结果，或在 JSON 模式用 `previous_result` 返回。模型自行决定下一步。

- `query_map`、`map_changes` 读取当前地图及最近 64 条带帧号的变化，查询不会重复融合相机帧。
- `inspect_evidence`、`describe`、`localize` 读取当前实例的证据、查看实拍裁剪并更新标签、查询空间关系。查询 `inspect_evidence(id)` 时还会返回该 ID 最近一次裁剪与最多三个不同机位的历史裁剪。证据工具不发出动作建议。
- `plan_observation(id)` 查询指定实例周围可见的观察标记。模型可以随后用 `observe` 移动。候选没有人工收益评分。默认 `verification_budget=3`，抵达观察位计次。耗尽后关闭 `plan_observation` 与 `observe`，仍可进近、复核及申请停止。预算耗尽不能代替身份、距离或新帧核验。总决策上限默认为 100。
- `recalibrate` 使用当前地图重新判读参考照片。识别阶段用 `bind`、`unresolved`、`defer`、`reject` 表达判断。导航中也可用 `defer` 暂缓当前绑定。

[EviNav](https://openreview.net/pdf?id=PT2mFt0N68) 第 3.4、3.5 节和附录 C.3 区分支持、未知和明确矛盾，并将观察建议与证据分开。本项目对单图任务记录外观 `appearance` 和主体归属 `ownership`。当前未看清时可保留同一实例已有的外观支持，归属每次重新判断。分裂后的新 ID 独立积累证据。

### 复用 SimpleUAV 的最后一步

[停止检查](../src/lightning_vln/core/image_goal/evidence.py)取当前已关联的实例掩码和检测框。只保留该实例的有效深度，调用原来的 `ground_bbox` 测距和 `can_stop` 检查身份及距离。在线阈值按本图像协议为 5 米，离线评测仍使用标注点。

1. 模型第一次提交可接受的 `stop` 后，记录当前实测位置、绑定 ID 和相机时间戳，返回 `stop_proposed`。无人机保持悬停，无新增航点或强制侧看。
2. 主循环获取四路新帧，更新地图和参考图归属。模型可以再次确认 `stop`、继续 `approach` 或选择 `observe`。
3. 只有同一位置和同一实例的新证据再次通过检查，第二个 `stop` 才终止。继续飞行、暂缓或换绑都会撤销上一次申请。只有首次申请就耗尽预算时，回合不算成功。

## 5. 在线建图与结果

首个有当前实拍依据的地标对应触发建图，先按时序回填缓存，再融合本轮四路 RGB-D。飞行时独立线程按顺序融合观测，制动后等候完成。局部地图保留最多 128 个实例，每个实例最多 512 个点。参考图对齐之前不会询问主体身份。默认调整预算为 6 次，若仍未对齐，回用模型通过逐次图像比较保留的实拍共视帧。

示例路径使用 SAM 自动掩码。直接复用 ConceptGraphs 的嵌套掩码扣除代码，移植三维点云重叠、外观特征关联与跨帧融合。每个相机最多处理 32 个掩码，未覆盖区域保持未分配。本项目维护相机坐标转换、实例编号、遮挡与分裂。上游版本、许可和具体差异见[第三方说明](third-party.md)。

整图对齐由模型判断。后续[参考图校准](../src/lightning_vln/core/image_goal/calibration.py)可以尝试 SIFT 与 PnP 重投影。配准不足时使用局部匹配支持的区域传递，或只标记对齐实拍帧，原图未知区域保持 `bbox=null`。全程允许视觉对齐后直接进入实例导航。

每个 ID 从建图起就保存最近一次实拍裁剪和最多三张来自其他位置的不同裁剪。用相机位置分散采样限制存储量，分裂出的新 ID 独立积累证据。参考图重判时最多附加六张局部裁剪，优先呈现旧绑定、分裂子实体和当前被遮挡的实体。更换观察位置、靠近或在拟停位重看后，模型都能利用更新后的地图重新选择。

| 区域证据 | 坐标和用途 |
|---|---|
| 参考图投影或区域传递 | `bbox` 对应参考图，`mode` 标明估计重投影或近似传递 |
| 对齐实拍图 | `aligned_bbox` 对应实拍中介图，`bbox=null` 时不作参考图坐标使用 |
| `live_only` | 即使配准成功也补入当前未投到参考图的实例，`camera` 和 `current_bbox` 对应现场相机 |
| `history_only` | 仅从地图读出，可能只在绕飞途中显露。可查裁剪、暂时绑定和进近，缺少本帧实测表面时不能停止 |

地图只提供空间证据。方位覆盖、边界状态和相对位置均不自动触发侧飞或授权停止。

每个回合在 `results/episode_XXXX/` 记录数据。

| 文件 | 可以检查的内容 |
|---|---|
| `tools.jsonl` | 两次门控、地图变化、校准模式、标记和航点对应关系、旧新 ID 与两次停止请求 |
| `calibration-*.jpg` | 对照日志中 `overlay_frame` 查看标记落在参考图还是实拍图 |
| `instance-map.json`、`instance-map.npz` | 建图后的终态摘要、证据历史、按 ID 保存的点云、特征和裁剪。数组 `crop_<ID>_0` 是最近一次 JPEG 字节，其余编号依次对应 `prior_origins_ned_m` 中的历史机位。加载数组时用 `allow_pickle=False` |
| `model.jsonl`、`decisions.jsonl` | 模型输出、执行动作、实际反馈 |
| `observations.zip`、`motion.jsonl`、`trajectory.jsonl` | 决策帧 RGB-D、控制检查与实际轨迹。飞行中的每张图不逐张归档 |
| `summary.json`、`evaluation.json` | 回合终态和有标注任务的离线分数 |

汇总见 `results/summary.json`。成功要求全程无碰撞、主动停止且最终位置到指定标注点的三维欧氏距离不超过 5 米。在线停止检查使用当前可见表面，可能与标注点不同。OSR 沿用原评分器的决策终点采样规则。缺少任一任务的最短路径时汇总 SPL 为 null。详细协议见[评测说明](benchmarks.md)。

若要核查一次遗漏恢复，沿 `tools.jsonl` 中的 `map_update`、`calibration`、`binding` 和 `audit` 对照父子 ID、候选集和绑定。在没有离线实例标注时，ID 改变本身不能证明纠正成功。

## 6. 主实验和消融

[配置定义](../src/lightning_vln/core/image_goal/variants.py)只接受下列 11 个 `variant` 值。示例与省略字段时的默认值都是 `full`。所有组使用同一套仿真、深度检查、决策步数上限及五米评分。每次执行动作占一次决策，工具查询和同一轮内的阶段切换不额外占步。不同组调用模型的次数可能不同。

| 主实验 | 具体执行路径 |
|---|---|
| `baseline` | 使用原 SimpleUAV 的 `goal_image` 输入、框选、深度定位、进近和停止。固定提示只说明图像任务，不提供实例信息 |
| `viewpoint_only` | 先用 W 标记探索和调整取景，然后交回原版框选控制器。两个阶段共用一个回合预算 |
| `mapping_only` | 首帧建图。直接比较参考图与当前实拍框，用实例 ID 定位和进近。无整图门控、反向校准、主动观察或二次停位确认 |
| `mapping_calibration` | 在上一组基础上启用参考图校准、历史候选和重判。用当前前视图作中介，明确标记未确认对齐 |
| `full` | 整图导航、共视即建图、对齐后校准、动态绑定、进近、主动观察和拟停复查 |

`mapping_only` 和 `mapping_calibration` 与完整方法共用实例动作接口，允许模型更新 ID。原版两组不建图，不要求 SAM 或 OpenCLIP 权重，其任务结束阶段使用 SimpleUAV 结构化 JSON 接口。若各组需要相同的传输协议，建议在模板中使用 `"tool_mode": "json_schema"`。使用原生工具模式时，`viewpoint_only` 需要服务同时支持函数调用和结构化 JSON。

| 以完整方法为基础的消融 | 关闭或改变的部分 |
|---|---|
| `no_viewpoint` | 不调用整图决策，首帧建图和判读。无绑定时可选择 `explore`，保留主动观察与拟停 |
| `late_mapping` | 共视后继续调整，不融合绕飞帧。确认对齐或触发兜底才建图 |
| `no_calibration` | 仅比较原图和现场实例，不进行配准、参考图投影或历史区域补入，不发布 `recalibrate` |
| `fixed_binding` | 首次绑定后只可复核该 ID。旧实体分裂或退役时不自动选子实体 |
| `no_active_observation` | 不发布 `plan_observation` 和 `observe`，保留进近和拟停核验 |
| `direct_stop` | 首次通过同一身份、实测深度和距离检查的停止申请直接结束 |

从一份完整配置生成各组独立的输入配置和输出路径。此步骤不加载权重或启动任何服务。生成的 `suite.json` 列出每组的 `config` 和 `output`。实际准备时检查文件和依赖。

```bash
python scripts/experiment.py image-suite --config configs/experiments/image-goal.local.json --output outputs/image-suite
for v in baseline full; do
  python scripts/experiment.py image-check --config "outputs/image-suite/configs/$v.json" || exit 1
  python scripts/experiment.py image-prepare --config "outputs/image-suite/configs/$v.json" --output "outputs/image-suite/runs/$v" || exit 1
done
```

启动同一场景和模型服务后，依次运行已准备的实验。需要配对比较时，模板必须使用带出生位和标注点的 `dataset`。

```bash
python scripts/experiment.py image-run --output outputs/image-suite/runs/baseline
python scripts/experiment.py image-run --output outputs/image-suite/runs/full
python scripts/experiment.py image-compare --baseline outputs/image-suite/runs/baseline --output outputs/image-suite/runs/full
```

`image-compare` 读取两份已结算实验的冻结快照与真实轨迹。要求清单、照片、源码、场景、模型名、预算和工具配置一致。两个建图实验还核对后端与权重摘要。按任务报告实际出生点偏差及全程采样航程。额外航程为被比较组减基准组，允许负值，保留失败与碰撞回合。两次运行的外部模型与仿真服务版本仍需单独记录。

## 7. 离线复核与认知指标

可用下列命令对照旧运行和新运行的首阶段日志。把目录改为各自包含 `results/summary.json` 的实验根目录。

```bash
python scripts/experiment.py image-review --output outputs/image-before
python scripts/experiment.py image-review --output outputs/image-after
```

在 `rows[].scene_diagnostics` 中，`choices.scan` 统计模型主动选择原地转向的次数，`scan_turns` 只统计执行成功的次数。可对照下一轮同框情况判断转向效果。`reference_scale_estimates` 和 `reference_scale_unavailable` 分别统计有、无可用尺度估计的共视报告。`reference_scale_coverage` 为前者占两者之和的比例，缺少报告时为 `null`。`reference_scale_directions` 和 `reference_scale_fallbacks` 分别列出估计方向与回退原因。

在 `rows[].scene_diagnostics` 中按从 0 开始的轮号核对 `first_shared_iteration`、`mapping_start_iteration`、`replayed_frames`、`fragmented_frames`、`alignment_iteration`、`alignment_fallback` 和 `calibration_count`。对比 `choices` 与 `arrivals`，以及 `selected_mark_kinds` 与 `reached_mark_kinds`，可区分模型选了哪个动作和控制器实际抵达哪个位置。`recovery_triggers` 与 `recovery_turns` 记录重新规划原因与成功转向次数。旧版日志缺少原始观察尺度和相机分布时，这些字段保留为 `null`。跨源码版本可分别复核日志，严格配对实验仍要求同版源码。

每次结算自动写入碰撞率、观察动作次数、观察频率和平均观察航程。观察频率的分母是日志中的高层决策总数。观察航程累计 `observe` 实际执行的 `travel_m`，包括途中受阻前已经飞过的路段。配对实验额外航程使用全程采样轨迹，二者分别统计。

`image-review` 只读取已结算结果。可以先导出与该次日志绑定的复核模板，结合原图、现场观测、校准叠加图和绑定记录填写，再执行第二条命令。模板应放在实验目录之外，不能覆盖已有文件。

```bash
python scripts/experiment.py image-review --output outputs/image-suite/runs/full --template outputs/full-labels.json
python scripts/experiment.py image-review --output outputs/image-suite/runs/full --labels outputs/full-labels.json
```

允许修改的字段只有 `initially_missing` 和各条 `bindings[].correct`。前者表示真正实例是否缺席首轮候选集，后者表示本轮选择是否正确。用 `true` 或 `false` 记录有依据的判断，无法判断时保留 `null`。没有绑定的轮次不能标为正确。协议校验任务 ID、运行日志摘要与各次绑定顺序，拒绝混用其他运行的编号。标注文件无法作为在线命令参数传入。

| 复核输出 | 分子与分母 |
|---|---|
| `initial_id_accuracy` | 首次判读正确的回合数 / 首次判读已复核的回合数 |
| `final_id_accuracy` | 最终判读正确的回合数 / 最终判读已复核的回合数 |
| `correction_rate` | 首轮错误且最终正确的回合数 / 首轮错误且最终已复核的回合数 |
| `missed_target_recovery_rate` | 首轮遗漏且最终正确的回合数 / 首轮遗漏且最终已复核的回合数 |
| `incorrect_rebinding_rate` | 更换后新 ID 错误的次数 / 新 ID 已复核的更换次数。连续非空 ID 变化算一次，忽略中间空绑定 |

`denominators` 列出各指标的实际分母。没有可用复核时对应指标返回 `null`。无实例 ID 的两组原始控制器只参与导航指标比较。仅有目标坐标时可以评估导航结果，不能据此判定绑定是否正确。
