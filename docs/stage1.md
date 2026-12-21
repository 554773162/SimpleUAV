# Stage 1 · 独立整图视角导航

**研究问题**　给定一张参考照片，无人机能否通过主动观察找到能恢复参考取景的可达视角？

**对齐标准**　当前单路实拍的整体构图、观察方位、相对尺度、透视关系和遮挡顺序均与参考图吻合。无需恢复原始拍摄坐标。仅有局部相似、处于同一场景、多路拼接或历史照片吻合都不足以确认对齐。

本实验只检验取景。模型声明对齐之后立即结束。能否实际拍到匹配取景、模型是否有机会确认、是否选对，由独立盲评分开检验。**尚无真实闭环结果证明四阶段优于原方法。**

[四阶段策略](../src/lightning_vln/core/image_goal/stage1.py) · [航点生成](../src/lightning_vln/core/image_goal/stage1_marks.py) · [配置](../configs/experiments/image-stage1.example.json) · [复现](#run) · [盲评](#blind)

<a id="investigation"></a>

## 持续调查与到达后的取景

[独立取景配置](../configs/experiments/image-stage1-investigation.example.json)和[完整导航配置](../configs/experiments/image-full-investigation.example.json)都设置 `stage1_search=investigation`。沿用[准备与运行步骤](#run)，替换配置文件，使用新的输出目录。已有配置保留原行为。独立模式不启用 `split_observation` 和 `scale_motion`。完整模式示例使用 RGB-D 实例建图。

本实现借鉴 [SOPAN 第 3 节](https://arxiv.org/html/2612.16723)中让同一线索产生多种观察方案、在选择前构造航点和持续调查的做法。这里的调查问题来自照片与实拍之间的空间对应。取景期间没有目标名称、实例框、标注位置或预建实例地图。

1. **先看实际变化。** [取景策略](../src/lightning_vln/core/image_goal/investigation.py)将原始参考图、当前四路原片、还在调查的支撑图、上次提供证据的图和模型保留的重访图交给模型。相同轮次的同一路图只出现一次。模型核对上次的预期与实际位移、朝向、执行状态和实拍，说明哪一路能回答上次问题。初次请求的上次效果为空。模型可以保留、修订、结束或撤销问题。线索由当前相机、图中坐标、与参考图的对应依据和待查关系组成，也可以没有线索。
2. **同时构造多种可选方案。** [空间工具](../src/lightning_vln/core/image_goal/observation_goals.py)对保留或新提出的线索分别尝试拉远、靠近、侧移和转向，另提供区域搜索、扫描和历史机位重访。没有有效深度时只沿世界系射线构造候选，不报告虚构的米数和成像倍率。历史机位不在视野内时可先朝来路转向。飞行航点须通过深度预检并在当前实拍上画出 W 编号。
3. **再选怎么飞和怎么看。** 第二次请求在当前图上用下沿带青色 L 编号的原片裁剪复查线索点，避免黄色 W 航点标记遮住视觉依据。每个 W 附实际标注相机、相对机头的前向和右向位移，负值表示相反方向。模型比较 G 编号对应的观察问题、W 航点、位移、预计到达偏航、视锥覆盖相机、尺度变化和动作数。相同 W 可以对应多个 G。转向航点飞行后可能暂时看不到线索，模型可选择再转向线索的两步方案。预计落入视锥只说明方向可见，遮挡和实际对应仍要由新实拍检查。模型返回选项、预期和选择依据。没有人工相似度分数触发阶段切换。
4. **执行已选动作。** 模型选定两步方案后，移动和原地回看各消耗一次决策预算。剩余一次时不提供两步方案。回看时按最新实测位置重新计算线索方向，深度无效时沿用原观察射线。回看不再请求模型，也不追加平移。每次取景决策至多两次模型请求，格式错误不追加修复请求。该上限仅适用于取景阶段。
5. **交接。** 两次请求使用相同的对齐标准。读图时只能提名当前一路实拍，证据不足填 `none`。第二次请求复核这一路，选择确认或继续取景。独立模式在 `aligned` 结束。完整模式在 `view_aligned` 用当前四路实拍启动实例建图，选中相机作为参考图校准的中介。随后沿用完整导航的前景反向校准、实例进近、拟停和复核。取景阶段没有用历史最佳图代替实拍的超时交接。总预算耗尽时直接结束。

### 平移受阻后的回看

当模型已选中两步线索观察方案，平移途中因深度保护停下（`blocked` 或 `unobserved_or_near_obstacle`），仅在已发出平移指令且起点到制动后位置的三维净位移超过 `Limits.arrival`（默认 0.5 米）时保留下轮原地回看。单步方案、未平移、仅有少量漂移、超时或碰撞均不追加回看。历史机位重访仍须到达所选航点才恢复历史朝向。

在 `investigations.jsonl` 中，平移的 `executed` 记录保留原始受阻状态，`turn_pending=true` 表示已安排回看。下一次 `review` 的 `execution` 同时包含平移和转向反馈。回看成功只表示已转向，能否再次看到线索仍由新实拍判断。

### 核对一次取景

在 `stage1.jsonl` 的 `select_observation` 记录中按 `choice` 查 `input.options`，再按 `mark` 查 `visible` 中的世界航点。按轮次和调查 ID 对照 `investigations.jsonl` 中的 `selected`、`executed`、下一次 `review`。选择和执行之间可能多一条 `arrival_turn`，这是已选回看的执行记录。实际位置、控制反馈和相机原片分别保存在 `trajectory.jsonl`、`decisions.jsonl` 和 `observations.zip`。模型原始输出见 `model.jsonl`。完整模式的建图、绑定和停止记录见 `tools.jsonl`。

可用任意保存了上述相机原片、位姿和参考图的旧回合做独立回放。下列命令只检查输入。调用现有模型时追加 `--run --base-url "$BASE_URL" --model "$MODEL"` 并换新输出目录。

```bash
python scripts/stage1_replay.py --investigation --episode "$episode" \
  --steps 0 13 30 --decisions 40 --output outputs/investigation-replay
```

每个指定轮次从空调查记录开始，保留原预算的剩余次数。回放输出 `results.jsonl` 和按轮次分目录的模型与取景日志。旧轨迹没有执行新选的动作，因此不能把下一张历史画面当成新动作的结果。持续调查和恢复成功率需通过新闭环检验。

<a id="split"></a>

## 分开判断是否保留照片和下一步如何飞

[V4 混合组](https://github.com/554773162/SimpleUAV/tree/68c2c5de345613680d49b4f07e29211a4d6f6837/experiments/barnyard-0/v4)第 0 轮已交接，之后 40 次全局决策都选择了移动。另一个可直接核对的现象是，局部代表图中心深度超出定位范围，40 轮没有一个可见的 `reframe`。把两个问题分开做对照。旧配置默认关闭两个开关，[新示例](../configs/experiments/image-stage1-split.example.json)同时开启，沿用 V4 的 `v1_then_observe`、`json_schema` 和 40 轮预算。

| 组别 | `split_observation` | `scale_motion` | 检查什么 |
|---|---|---|---|
| A | false | false | 复测原混合接口 |
| B | true | false | 原图独立选图能否改变全局保留、进入绕行和综合判断的情况 |
| C | false | true | 联合决策下拉远候选能否出现，是否被选中，计划爬升实际完成了多少 |
| D | true | true | 两项合用时能否实际获得并确认匹配画面 |

两个开关也支持 `v3`，纯 `v1` 不经过四阶段，不能启用。每组用新目录，保持场景、参考图、初始位姿、模型和请求协议相同。冻结和运行见[第 4 节](#run)，把示例文件名换成 `image-stage1-split.example.json`。开关随配置、单回合记录与汇总结算保存。保持建图关闭。

### 原图判断与飞行动作

1. 混合组保留原有 V1 提案和局部交接。交接后先比较原始参考图、已有阶段实拍与当前四路未画 Mark 的原图。全局阶段仍提供上轮四路原图。选图请求不含选点列表、动作历史或上轮理由，不要求给图中物体命名。
2. 全局判断可用 `KEEP` 保留当前图、`REUSE` 保留上一轮的图、`REVISIT` 重选阶段、`CONTINUE` 请求继续取景。一张可供换方位比较的全局照片无需已经对齐。保留后进入绕式观察。刚进入绕式时还没有侧向位移，直接选择飞行动作。后续继续沿用第 3 节的实际位移检查。
3. 需要继续取景或重选阶段时，才在当前实拍副本画 Mark。模型只在 `MOVE(W…)` 和 `SCAN` 中选择。同一轮最多执行一个飞行动作。综合判断仍只允许对当前一路实拍声明 `ALIGN`。没有自动保留、按轮数强制推进或预算到期自动对齐。
4. `stage1.jsonl` 中用 `purpose=observation` 和 `purpose=flight` 区分两次请求，局部提案与交接沿用旧记录。对比时分别统计有保留机会的判断次数、实际保留来源、进入绕式及综合判断的轮次、总调用数和耗时。相同飞行预算下，拆分可能增加模型调用与悬停时间。

### 无有效中心深度时的拉远与斜升

全局阶段的中心深度无效时，仅从局部代表图的世界系水平光轴生成反向或斜后方向，不给远景假设距离。下视相机不作水平方向依据。历史方位可能已过时，实际是否扩大取景需用下一轮实拍判断。只有通过当前深度检查、可投影且未被去重的航点才交给模型。

向上的 `ascent` 和 `reframe` 同时预检整段和首个短控制步。原方向未通过时可试一次较缓斜率，保持航段长度和水平朝向，将原方向垂直分量减半后归一化。上一段计划爬升且触发深度保护时，下一次全局候选优先尝试缓坡。两种斜率应用相同的安全检查。选点后仍按实时深度执行，受阻会停下，没有盲升或自动重飞。

核对 `stage1.jsonl` 中的 `has_depth_anchor`、`uses_view_direction` 和各个可见航点的 `kind`、`reduced_slope`。再按轮次和 W 编号关联 `decisions.jsonl`，读取 `execution` 的 `planned_climb_m`、`actual_climb_m`（净升高为正，包含漂移）、`control_commands` 和 `status`。选中斜升不代表获得了更高机位。

### 在 V4 旧轨迹上先做同帧对照

从[归档](https://github.com/554773162/SimpleUAV/tree/68c2c5de345613680d49b4f07e29211a4d6f6837/experiments/barnyard-0/v4/v1_then_observe/results/episode_0000)取 `observations.zip`、`reference.jpg`、`trajectory.jsonl`、`stage1.jsonl` 放入同一目录。下面用独立工作树保留新代码。

```bash
git fetch origin experiments/barnyard-0-stage1-v4
git worktree add --detach ../stage1-v4-archive 68c2c5de345613680d49b4f07e29211a4d6f6837
episode=../stage1-v4-archive/experiments/barnyard-0/v4/v1_then_observe/results/episode_0000
python scripts/stage1_replay.py --global-observation --episode "$episode" --output outputs/global-check
```

默认只重建第 30、31、32 轮各两条请求。模型服务可用时再运行下列命令。

```bash
python scripts/stage1_replay.py --global-observation --episode "$episode" --output outputs/global-model \
  --steps 30 31 32 --run --base-url http://127.0.0.1:8000/v1 --model Qwen3.6-35B-A3B-FP8
```

`joint` 重建旧全局请求，`observation` 用同一批实拍独立选图。每轮沿用当时已有的局部图和上轮图，不串接离线回答，不飞行。两种请求同时改变选项、提示、Mark 和动作历史，只能比较整套接口。预览的 `request_sha256` 对消息、schema 和工具定义取摘要，与归档中完整 HTTP 请求体的哈希口径不同。取景获取和确认效果仍需新轨迹与[盲评](#blind)检验。

<a id="search"></a>

## 起步探索对照

同一 `variant=stage1` 提供四种 `stage1_search` 设置。默认值 `v3` 保留旧配置的行为。四个设置都忽略目标标注，不加载实例建图权重。对照实验请统一任务清单、出生位、模型、请求协议和轮次预算，为每组准备独立输出目录。

| 设置 | 局部探索如何选择 | 何时确认 |
|---|---|---|
| [investigation](#investigation) | 保留跨航段的调查问题，由模型对照实拍并选择观察航点和到达朝向 | 只提名并确认当轮实拍 |
| [v3](../configs/experiments/image-stage1.example.json) | 同一请求在 MOVE、SCAN 和 KEEP 中单选 | 仅在 review 中确认 |
| [v1](../configs/experiments/image-stage1-v1.example.json) | 复用 [007ae17 的探索提示和动作](https://github.com/554773162/SimpleUAV/blob/007ae17653cdf015ac6f51f671f060bee4d488ec/src/lightning_vln/core/image_goal/tools.py#L9-L14)，每次移动同时报告最相似相机、共视判断、是否更新历史照片、航点和理由 | 可以直接确认当前相机，首次共视后的六步调整预算耗尽则记录 `viewpoint_fallback`，不计为对齐 |
| [v1_then_observe](../configs/experiments/image-stage1-v1-observe.example.json) | 与 v1 使用同一个探索请求，单独决定是否保留画面进入全局观察 | 必须经过 global、orbit 和 review，探索中的 align 只能提名局部实拍 |

**探索与交接。** 两个新增配置使用 `function_calling`，与 V1 归档相同。比较 V3 时也将其配置中的 `tool_mode` 设为同一值。先使用 [V1 请求](../src/lightning_vln/core/image_goal/v1_request.py)比较原始参考图与四路 Mark 图。保留最近四轮探索动作、理由和执行状态，按原版最多保留八个受阻方向，并沿用位置和方向的局部过滤。首次共视前没有历史共视图。V1 的相似相机与选中航点可以不同。

[交接策略](../src/lightning_vln/core/image_goal/stage1_search.py)只在 `v1_then_observe` 生效。

1. 当 V1 报告共视时，直接保留其选中的相机原图。尚未共视时，另发一次只含参考图与四路无标记实拍的请求。模型看不到前一次的理由、拟选航点或共视回答，可选 `CONTINUE` 或 `KEEP(camera)`。
2. 选择继续时执行原提议。没有可见航点时重新检查当前可用的移动或转向选项。保留照片时取消原提议，同一帧进入全局观察。每轮最多执行一次飞行动作。未执行的提议不写入动作历史。
3. 后续观察阶段不接收 V1 的理由。若退回 local，当轮沿用四阶段的重选保护，先移动或转向，下一轮用新的观测重新开始 V1 探索。

**比较边界。** 仅复原 V1 的起步探索。旧版共视后启动建图并最终进入实例导航，这里的三种模式一直关闭建图，`mapping` 维持 false。交接会增加请求和悬停时间，模型仍可能持续选择继续探索。请分别报告决策轮次、模型请求、实际航程和盲评结果。单条轨迹不能确定哪项接口改动导致航线变化。

## 1. 为什么独立实现

现有 `viewpoint_only` 在取景结束后接回 SimpleUAV 的实例导航。现有整图分支还要求模型先写出多个参照、名称和对应区域，并根据共视报告开放一部分航点。这些环节会同时影响观察的组织和后续任务。新入口直接从当前实拍进入四阶段策略，保留原有 11 组实验以便独立回归。

设计从两个具体观察出发。

- [E3 选图记录](https://github.com/554773162/SimpleUAV/blob/9a578f3e64bbb15a4691fbb5092e3346142ce2f4/experiments/barnyard-0/v1/Barnyard0-offline-7Isa6CUG/results.csv)中，第 12 轮右视与第 13 轮前视、第 15 轮右视与第 16 轮前视两组比较，交换排列后仍各自选中了前一张较宽的实拍。这说明在这两对照片上可以观察到稳定的相对选择。它没有测量模型能否飞到相应机位。新入口把选择已有实拍和产生新实拍分开记录。
- [E6 的 C 组](https://github.com/554773162/SimpleUAV/blob/2a145fb4e11aa347ecdedf61c068daf2ba6156df/experiments/barnyard-0/v2/README.md)左右转向后几乎回到原机位，模型对是否对齐的判断发生变化。原地转向能查看盲区，却没有提供绕行所需的平移证据。因此本实验保留转向，同时检查绕式观察期间的实际位移。不能根据该案例推断转向造成了误判。

**待检验的假设**　先让模型分别选择能提示场景位置、呈现整体布局、展现另一方位的实拍，再联合比较，可能改善取景的获得与选择。本版本规定观察任务的先后顺序，由模型选择机位和照片。强制绕行可能让已经到达的匹配画面错过确认机会，盲评也要记录这一代价。

## 2. 一次决策如何发生

下文第 2、3 节说明原版 v3。混合配置在交接之后沿用相同的全局、绕式和综合判断流程。每轮开始先制动并获取四路同步观测。策略通过相同的模型接口选择本轮开放的一个选项。保留照片时可继续用这次观测进入下一阶段。执行移动或转向后必须重新采集，确认则结束。每轮最多执行一个外部动作。

| 阶段 | 需要模型判断什么 | 能做什么 | 进入下一阶段的证据 |
|---|---|---|---|
| 局部 `local` | 哪一路有值得进一步查看的局部空间线索 | 探索、转向、选当前实拍 | `KEEP(camera)` 保留一张原图。可以在出生位置直接保留，无需先贴近或确认共视 |
| 全局 `global` | 能否看清局部区域与周围环境的排列 | 拉远、斜升、沿可见来路回退、继续移动或转向 | `KEEP(camera)` 取当前图，或 `REUSE(camera)` 取上轮图。范围已足够时允许复用同一机位 |
| 绕式 `orbit` | 从另一方位观察同一区域后，空间排列有什么不同 | 选择侧移或短弧 Mark，必要时转向重新看场景 | 有实际横向位移后才开放 `KEEP(camera)`，由模型选择能提供新方位证据的当前图 |
| 综合 `review` | 当前哪一路实际取景与参考图吻合 | 继续调整、回到此前的观察任务，或确认当前一路 | 只有本阶段能选 `ALIGN(front/left/right/down)`，不能选历史图或多路拼接 |

### 观察选择和飞行动作

- `KEEP`、`REUSE` 和 `REVISIT` 只操作观察记录。每阶段保留一张代表照片，按轮次和相机定位原图。全局观察额外开放上一决策轮的四路实拍，便于比较移动前后。这个窗口和代表照片数量均为本版的实现选择。
- `REVISIT(local)` 清空三张代表图，重新探索。`REVISIT(global)` 保留局部图，重新取得全局和绕式图。`REVISIT(orbit)` 保留局部和全局图，重新绕行。只可回到已完成的阶段。重选后本轮须先移动或转向，防止同一帧反复切换。历史轨迹和原始归档仍保留。
- `MOVE(W…)` 从当前图像的可见 Mark 中选一点，`SCAN(left/right/back)` 相对当前机头左转、右转或回头。机头先转向航点再移动，实际动作结果会送回下一轮。没有可显示航点时仍可转向。
- `ALIGN(camera)` 是对当前一幅图的声明。预算耗尽保留 `decision_limit`，碰撞优先记 `collision`。没有从历史中自动选最佳照片的兜底，也不发出实例导航的 `STOP`。

**一条示例路径**　下表仅演示控制流，W 号由每次调用重新产生。

| 决策轮 | 模型的选择 | 本轮产生的实际结果 |
|---|---|---|
| 0 | 局部选 `KEEP(left)`，全局选 `SCAN(back)` | 保存左视原图，原地回头查看来路 |
| 1 | 全局选 `MOVE(W…)` | 按画面上可见的回退或斜升点飞行 |
| 2 | 全局选 `KEEP(front)`，绕式选 `MOVE(W…)` | 保存前视原图，尝试侧向绕行 |
| 3 | 实际侧移足够，绕式选 `KEEP(right)`，综合判断选 `SCAN(left)` | 保存右视原图，转向后重拍 |
| 4 | 综合判断选 `ALIGN(front)` | 只登记第 4 轮前视作为模型的最终选择 |

若第 2 轮只完成偏航就触发深度保护，第 3 轮不能据此提交绕式实拍。若已发生部分平移，程序使用实际结果检查是否产生了侧移，不能仅凭航点计划或 `reached` 判断。

## 3. 给模型什么，空间工具做什么

**模型输入**　每次包含去除元数据的参考图、已保留的阶段原图、当前四路投影 Mark 的画面。全局阶段可另带上一轮四图。综合判断共 8 张图，即 1 张参考图、3 张阶段原图、4 张当前图。全局阶段最多 10 张。相同来源的图可能同时承担不同角色，图片张数不代表独立机位数。

模型还接收本轮选项、Mark 类型和最近动作的执行状态。默认取 SimpleUAV 的 4 条动作记录。请求没有目标名称、地标清单、待填框、目标坐标、参考相机位姿、航点坐标或上一轮解释。日志中的坐标只用于执行和复核。选择 `json_schema` 时返回一个 `choice` 字段，如 `{"choice":"KEEP(left)"}`。选择 `function_calling` 时调用 `choose_view`，使用同一组选项。提前确认、失效 W 号、无效相机均无法通过校验。

**航点生成**　沿用 [候选生成](../src/lightning_vln/core/image_goal/candidates.py)、[绕行与重取景](../src/lightning_vln/core/image_goal/framing.py)、[回退和转向](../src/lightning_vln/core/image_goal/recovery.py)、[图像标记](../src/lightning_vln/core/image_goal/marks.py) 和 [飞行执行](../src/lightning_vln/core/image_goal/execution.py)。空间工具利用机载内外参和当前深度完成可通行性预检。只在当前相机可见的方向投影，每条射线最多显示一个 W。若要从后方退出，可先回头，再检查新画面中的 Mark。飞行中仍有逐段深度检查和碰撞检测。

**临时绕行参照**　全局观察阶段用局部代表图的中心深度提供拉远方向。进入绕式观察后改用全局代表图的中心深度。该读数只近似描述镜头中心所见表面，可能落在背景，不能代表已定位的地标。深度无法使用时仍可沿与全局照片水平光轴垂直的方向侧移。转向不会把机头的新方向误当成之前全局图的光轴。无水平光轴时用当前两侧相机。候选不使用预设的场景绕飞半径或信息增益分数。

**什么算实际绕行**　沿用控制器的到达容差 `Limits.arrival`，默认 0.5 米。检查两项水平侧向位移都超过容差。

1. 本次绕式任务中，确实发过平移指令的航段，按实际起止位置累加净位移后取侧向分量。
2. 当前决策位置相对于所选全局拍摄位置的侧向分量。

侧向以全局图水平光轴为基准，下视使用水平位移。这样能排除只转头、无平移指令、纯前进及绕回原位的情况。它只检查发生了位移，无法保证新图展示了同一区域或改善了取景，这仍需模型判断。局部与全局允许同图，不能据此声称每条轨迹都改变过观察尺度。

<a id="run"></a>

## 4. 检查、冻结与运行

使用 Python 3.12。在仓库根目录执行。默认 v3 提示协议是 `stage1_visual_observation_v1`，结果协议是 `uavon_stage1_viewpoint_v1`。源码清单已提交。若自行修改源码，先在开发仓库运行 `python scripts/experiment.py refresh-source`，再准备新目录。

```bash
python -m pip install -r requirements/image-goal.txt
PYTHONPATH=src:scripts:tests python -B -m unittest discover -s tests -p 'test_stage1*.py' -v
cp -n configs/experiments/image-stage1.example.json configs/experiments/image-stage1.local.json
```

编辑本地配置的 `scene`、`dataset`、服务地址、车辆和模型名称。配置中的文件路径相对配置所在目录，图片路径相对任务清单。单张图片可以删除 `dataset`，改用 `goal_image`，仿真器按默认出生位准备。若要比较同一任务的不同方法，应使用明确的出生位置和姿态。

任务清单接受原有格式，也接受下面的无标注格式。示例出生位仅用于说明格式。实际使用前应选用对应场景的有效任务。

```json
[
  {
    "map_name": "Barnyard_test",
    "episode_id": 0,
    "goal_image": "reference.png",
    "start_pose": {
      "start_position": [0, 0, -10],
      "start_quaternionr": [0, 0, 0, 1]
    }
  }
]
```

出生位使用世界 NED 米制坐标和 xyzw 四元数，传给仿真器。已有清单中的 `pose`、`info` 字段在这一入口会被忽略。无需提供任何建图参数或权重。如显式设置 `mapping_backend`，只接受 `none`。

### 复用 Barnyard 第 0 集的原始输入

可选。已有归档时，可把配置中的 `dataset` 直接指向原始 [tasks.json](https://github.com/554773162/SimpleUAV/blob/9a578f3e64bbb15a4691fbb5092e3346142ce2f4/experiments/barnyard-0/v1/SimpleUAV-calibration-test-qa1lxO7U/tasks.json)，并保留其相对路径指向的原始 PNG。也可用以下命令从固定提交导出两份输入，不切换代码分支。归档分支包含较大的历史文件。

```bash
git fetch origin experiments/barnyard-0-offline-v1
rev=9a578f3e64bbb15a4691fbb5092e3346142ce2f4
archive=experiments/barnyard-0/v1
trial=SimpleUAV-calibration-test-qa1lxO7U
mkdir -p configs/local
inputs=$(mktemp -d configs/local/stage1-input.XXXXXX)
mkdir "$inputs/trial" "$inputs/reference"
git show "$rev:$archive/$trial/tasks.json" > "$inputs/trial/tasks.json"
git show "$rev:$archive/reference/000000_rgb.png" > "$inputs/reference/000000_rgb.png"
cp configs/experiments/image-stage1.example.json "$inputs/trial/config.json"
cfg="$inputs/trial/config.json"
```

此时将下节的 `cfg` 指向刚生成的配置，保留 `dataset` 为 `./tasks.json`。原始 PNG 经项目的参考图读取函数生成模型 JPEG，归档的参考 JPEG SHA-256 为 `ed2a5b72243b9382d1b3496c7fb4f698a6d4df0e34e12f76d88c34938882ca44`。直接用预览 JPEG 作为输入会再次压缩。

### 运行一个新实验

使用上述 Barnyard 输入时沿用已有的 `cfg`。手工配置时，先执行 `cfg=configs/experiments/image-stage1.local.json`。

```bash
out=outputs/stage1-001
python scripts/experiment.py image-check --config "$cfg"
python scripts/experiment.py image-prepare --config "$cfg" --output "$out"
```

前两步只做本地检查和冻结。服务需支持多图和所选的输出协议。启动对应的 AirSim 场景及兼容 Chat Completions 的模型服务后执行下列命令。若模型服务需要密钥，使用环境变量 `IMAGE_GOAL_API_KEY`。参考图和实拍会传给配置的模型服务。

```bash
python scripts/experiment.py image-run --output "$out"
```

示例配置给 40 个决策轮。原版 v3 每轮最多 4 次高层选择。混合配置会额外发出交接判断请求。格式校验出错时底层传输还可重试一次。决策轮数、调用次数和飞行距离应分别报告。长时间无进展仍可能耗尽预算。

### 读取与追溯

- `portable-contract.json` 记录冻结文件和外部输入摘要。运行读取 `frozen/`，其中含此次盲评脚本。不同代码版本、新参数和重复试验使用不同输出目录。另存 `git rev-parse HEAD` 结果便于定位代码提交。
- `results/summary.json` 给出回合数、碰撞数和 `declared_alignments`。最后一项只统计模型在无碰撞结束时发出的确认。
- `results/episode_0000/summary.json` 给出结束原因、决策轮数、阶段、代表图来源、最终相机和轮次。每个 `stage1.jsonl` 事件记录观察阶段、照片来源、实际开放的选项、可见 Mark 和模型选择。`stage1_requests` 统计高层选择请求，含格式修复的实际响应见 `model.jsonl`。
- `reference.jpg` 和 `observations.zip` 保存参考 JPEG 及每个决策轮的四路无标记实拍、深度和相机参数。每轮的平移、转向、制动和深度保护见 `decisions.jsonl`、`motion.jsonl`、`trajectory.jsonl`。飞行控制周期的深度采样不作为模型的可选实拍。
- 本协议不会输出实例地图、绑定记录、目标距离或 SR/SPL。原有 `image-suite`、`image-compare`、`image-review` 继续服务于实例导航协议。

- 新的探索记录中，`v1_actions` 表示 V1 声明的动作，`v1_response` 保存原响应，`choice` 记录提议。混合模式用 `NOMINATE` 记录局部对齐提名，`direct_handoff` 记录共视交接相机。独立判断的 `phase` 为 `handoff`。统计执行动作时使用 `decisions.jsonl`。只把 `ALIGN` 计入盲评确认机会。

<a id="replay"></a>

### 第 7、8 轮同帧对照

[回放脚本](../scripts/stage1_replay.py)复用已存档的四路 RGB-D、相机位姿和当轮可见航点。按每轮重画一次 Mark，核对编号和顺序，在相同五张图上比较请求。仅使用该轮之前的执行历史。每轮独立重放，不会把某个条件的回答传给下一轮，不连接飞行器。

使用新 V1 对照生成的回合时，默认读取其中的 `reference.jpg`。旧 V1 的 `tools.jsonl` 归档如没有该文件，另加 `--reference "$inputs/reference/000000_rgb.png"`。必须保留 `observations.zip` 或展开的 `observations/`。只有文本日志时无法恢复画面。默认检查第 7、8 轮，要求当时仍在初始探索，可用 `--steps` 选择其他轮次。

```bash
episode="$out/results/episode_0000"
python scripts/stage1_replay.py --episode "$episode" --output outputs/replay-check
```

该命令只生成 `requests.json`，包括图片摘要、Mark、请求摘要和跳过原因。实际请求模型需指定服务地址、模型和单独的新目录。

```bash
python scripts/stage1_replay.py --episode "$episode" --output outputs/replay-model \
  --steps 7 8 --run --base-url http://127.0.0.1:8000/v1 \
  --model Qwen3.6-35B-A3B-FP8 --tool-mode function_calling
```

| 条件 | 相对于 V1 的改动 |
|---|---|
| `v1` | 保留原有比较、理由和动作 |
| `no_view` | 取消单独报告最相似相机的要求 |
| `no_history_reason` | 不回传此前理由，当前仍输出理由 |
| `no_reason` | 不回传此前理由，也不输出本轮理由 |
| `expanded_actions` | 在原接口中增加原地转向与保留实拍 |
| `v3` | 使用原版 V3 的局部提示、动作历史和单选接口 |

标记相同仅保证比较的是相同选项，不保证飞到任一位置后能改善取景。比较 `results.jsonl` 的选择时，先检查输入摘要。不同接口的移动名称按 `explore` 与 `move` 对应转换。原始历史缺少理由时，脚本跳过依赖历史理由的条件。若要研究某个航点的实际效果，仍需在仿真中执行并重新观察。

<a id="blind"></a>

## 5. 把获取和判断分开评估

导出到实验目录之外的全新目录。公开包将参考与候选原图并排展示。候选随机编号并打乱顺序，不展示回合号、相机名、航点、模型动作或是否被选中。

```bash
review=outputs/stage1-001-review
python "$out/frozen/scripts/stage1_review.py" export --results "$out/results" --output "$review"
```

仅将 `blind/` 交给评审者，保留 `private.json` 用于恢复对应关系。打开 `blind/index.html`，按文首的对齐标准逐张比较，在 `blind/labels.csv` 中填 `yes`、`no` 或 `unsure`，未评的留空。不要用已知目标类别、位置或是否接近某个物体作为取景的判断依据。

```bash
python "$out/frozen/scripts/stage1_review.py" score --output "$review"
```

| 输出指标 | 分母和含义 |
|---|---|
| `acquisition_rate` | 能判定是否拍到的回合中，任意决策轮的四路画面至少有一幅被判对齐的比例 |
| `acquired_when_offered` | 能判断的回合中，至少有一幅匹配实拍当时确实开放了相应 `ALIGN` 选项的比例 |
| `selection_given_acquired` | 曾经拍到且最终选择可判定的回合中，最终选对的比例。包含早期拍到但不能确认的情况 |
| `selection_given_eligible` | 真正有过可确认匹配画面且最终选择可判定的回合中，最终选对的比例 |
| `alignment_precision` | 已确认且选择可判定的回合中，所选实拍被判对齐的比例 |

各项均给出分子、分母和比例。缺一张标签则该回合暂不结算。没有明确的 `yes` 且有 `unsure` 的集合不能证明未拍到。确认照片为 `unsure` 时不推定正确或错误。已获得机会却没有确认或遇到碰撞，计为未选中。日志不完整时，依赖开放选项的指标保留未知。没有可用分母时比例为 `null`。

**读数示例**　某一回合第 2 轮的右视被判匹配，直到第 5 轮才进入综合判断，之后再无匹配画面。该回合已经拍到过，但没有一次在匹配画面上开放确认。只有对齐选项真正开放时，才能讨论模型当时是否错过了确认机会。独立盲评仍可能有分歧，单条轨迹不足以证明某种观察顺序更优。

## 6. 版本与边界

持续调查的基线为 [`c05a5f1`](https://github.com/554773162/SimpleUAV/commit/c05a5f1a7b7e856a3a32503c3b348751092686d8)。如需单独评估受阻回看，可检出 [`80b1131`](https://github.com/554773162/SimpleUAV/commit/80b1131e9d7f94f2aa7f239b02e5bb76e76d9f90)（`stage1_investigation_v1_lookback`）。`stage1_investigation_v2` 同时统一了取景提名、复核和盲评说明。可在 `model.jsonl` 的 `prompt_version` 核对版本。对比时使用同一套盲评标准，分别保存各版本的冻结目录。

开发基线为 [`1e16671`](https://github.com/554773162/SimpleUAV/commit/1e16671425b061c92ec7a62ae2e104f6d55a47d4)，取景实现为 [`2e996cd`](https://github.com/554773162/SimpleUAV/commit/2e996cd4c66db8ed3e34af2b97823a0b0d97c2dd)。原有配置不使用 `stage1` 即可继续原有实验。需要严格复现旧版本时，在独立工作树检出对应提交，保留已有冻结目录。

[闭环测试](../tests/test_stage1_policy.py)使用合成四路观测、模拟飞行世界和预设的模型响应，实际经过模型接口解析、运动控制、归档和评分。它验证协议和错误处理，不能代替真实模型在 AirSim 中的导航实验。
