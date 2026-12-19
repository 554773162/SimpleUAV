# Stage 1 · 独立整图视角导航

**研究问题**　给定一张参考照片，无人机能否通过局部、全局和绕式观察，在当前某一路相机中恢复相近的观察方位、整体布局、尺度、透视及遮挡顺序？

本实验只检验取景。模型声明对齐之后立即结束。能否实际拍到匹配取景、模型是否有机会确认、是否选对，由独立盲评分开检验。**尚无真实闭环结果证明四阶段优于原方法。**

[四阶段策略](../src/lightning_vln/core/image_goal/stage1.py) · [航点生成](../src/lightning_vln/core/image_goal/stage1_marks.py) · [配置](../configs/experiments/image-stage1.example.json) · [复现](#run) · [盲评](#blind)

## 1. 为什么独立实现

现有 `viewpoint_only` 在取景结束后接回 SimpleUAV 的实例导航。现有整图分支还要求模型先写出多个参照、名称和对应区域，并根据共视报告开放一部分航点。这些环节会同时影响观察的组织和后续任务。新入口直接从当前实拍进入四阶段策略，保留原有 11 组实验以便独立回归。

设计从两个具体观察出发。

- [E3 选图记录](https://github.com/554773162/SimpleUAV/blob/9a578f3e64bbb15a4691fbb5092e3346142ce2f4/experiments/barnyard-0/v1/Barnyard0-offline-7Isa6CUG/results.csv)中，第 12 轮右视与第 13 轮前视、第 15 轮右视与第 16 轮前视两组比较，交换排列后仍各自选中了前一张较宽的实拍。这说明在这两对照片上可以观察到稳定的相对选择。它没有测量模型能否飞到相应机位。新入口把选择已有实拍和产生新实拍分开记录。
- [E6 的 C 组](https://github.com/554773162/SimpleUAV/blob/2a145fb4e11aa347ecdedf61c068daf2ba6156df/experiments/barnyard-0/v2/README.md)左右转向后几乎回到原机位，模型对是否对齐的判断发生变化。原地转向能查看盲区，却没有提供绕行所需的平移证据。因此本实验保留转向，同时检查绕式观察期间的实际位移。不能根据该案例推断转向造成了误判。

**待检验的假设**　先让模型分别选择能提示场景位置、呈现整体布局、展现另一方位的实拍，再联合比较，可能改善取景的获得与选择。本版本规定观察任务的先后顺序，由模型选择机位和照片。强制绕行可能让已经到达的匹配画面错过确认机会，盲评也要记录这一代价。

## 2. 一次决策如何发生

每轮开始先制动并获取四路同步观测。策略通过相同的模型接口选择本轮开放的一个选项。保留照片时可继续用这次观测进入下一阶段。执行移动或转向后必须重新采集，确认则结束。每轮最多执行一个外部动作。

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

使用 Python 3.12。在仓库根目录执行。当前版本提示协议是 `stage1_visual_observation_v1`，结果协议是 `uavon_stage1_viewpoint_v1`。源码清单已提交。若自行修改源码，先在开发仓库运行 `python scripts/experiment.py refresh-source`，再准备新目录。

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

示例配置给 40 个决策轮。每轮最多 4 次高层选择，格式校验出错时底层传输还可重试一次。决策轮数、调用次数和飞行距离应分别报告。该版本没设置强制转头次数、对齐倒计时或自动接受历史图的规则。长时间无进展仍可能耗尽预算。

### 读取与追溯

- `portable-contract.json` 记录冻结文件和外部输入摘要。运行读取 `frozen/`，其中含此次盲评脚本。不同代码版本、新参数和重复试验使用不同输出目录。另存 `git rev-parse HEAD` 结果便于定位代码提交。
- `results/summary.json` 给出回合数、碰撞数和 `declared_alignments`。最后一项只统计模型在无碰撞结束时发出的确认。
- `results/episode_0000/summary.json` 给出结束原因、决策轮数、阶段、代表图来源、最终相机和轮次。每个 `stage1.jsonl` 事件记录观察阶段、照片来源、实际开放的选项、可见 Mark 和模型选择。`stage1_requests` 统计高层选择请求，含格式修复的实际响应见 `model.jsonl`。
- `reference.jpg` 和 `observations.zip` 保存参考 JPEG 及每个决策轮的四路无标记实拍、深度和相机参数。每轮的平移、转向、制动和深度保护见 `decisions.jsonl`、`motion.jsonl`、`trajectory.jsonl`。飞行控制周期的深度采样不作为模型的可选实拍。
- 本协议不会输出实例地图、绑定记录、目标距离或 SR/SPL。原有 `image-suite`、`image-compare`、`image-review` 继续服务于实例导航协议。

<a id="blind"></a>

## 5. 把获取和判断分开评估

导出到实验目录之外的全新目录。公开包将参考与候选原图并排展示。候选随机编号并打乱顺序，不展示回合号、相机名、航点、模型动作或是否被选中。

```bash
review=outputs/stage1-001-review
python "$out/frozen/scripts/stage1_review.py" export --results "$out/results" --output "$review"
```

仅将 `blind/` 交给评审者，保留 `private.json` 用于恢复对应关系。打开 `blind/index.html`，对照整图方位、占幅、空间排列和遮挡顺序，在 `blind/labels.csv` 中填 `yes`、`no` 或 `unsure`，未评的留空。不要用已知目标类别、位置或是否接近某个物体作为取景的判断依据。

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

开发基线为 [`1e16671`](https://github.com/554773162/SimpleUAV/commit/1e16671425b061c92ec7a62ae2e104f6d55a47d4)，取景实现为 [`2e996cd`](https://github.com/554773162/SimpleUAV/commit/2e996cd4c66db8ed3e34af2b97823a0b0d97c2dd)。原有配置不使用 `stage1` 即可继续原有实验。需要严格复现旧版本时，在独立工作树检出对应提交，保留已有冻结目录。

[闭环测试](../tests/test_stage1_policy.py)使用合成四路观测、模拟飞行世界和预设的模型响应，实际经过模型接口解析、运动控制、归档和评分。它验证协议和错误处理，不能代替真实模型在 AirSim 中的导航实验。
