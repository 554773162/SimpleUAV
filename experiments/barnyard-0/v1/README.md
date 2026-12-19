# Barnyard 第 0 集 · 从取景判断到航点选择

本目录保存 SimpleUAV 在 **Barnyard_test 第 0 集**的历史飞行、使用同一张参考照片和四路实拍完成的三组离线测试，以及复核两者所需的证据。研究问题是无人机如何发现当前观察过于局部，如何选到能恢复参考照片空间关系的下一视角。

| 想查什么 | 先打开哪个文件 |
| --- | --- |
| 查看三组实验的输入、Mark、模型原话和对照画面 | [离线图文报告](Barnyard0-offline-7Isa6CUG/report.html) |
| 筛选第 13、30 轮的判断、所选编号和实际位移含义 | [离线结果表](Barnyard0-offline-7Isa6CUG/results.csv) |
| 按轮次查看原始飞行、四路画面、航点和轨迹 | [飞行回放](SimpleUAV-calibration-test-qa1lxO7U/replay.html) · [逐轮摘要](SimpleUAV-calibration-test-qa1lxO7U/rounds.csv) |
| 追查候选如何产生、选了哪个航点、执行结果如何 | [tools.jsonl](SimpleUAV-calibration-test-qa1lxO7U/barnyard-0/results/episode_0000/tools.jsonl) · [decisions.jsonl](SimpleUAV-calibration-test-qa1lxO7U/barnyard-0/results/episode_0000/decisions.jsonl) |
| 读取每轮原图、米制深度、相机姿态和时间戳 | [observations.zip](SimpleUAV-calibration-test-qa1lxO7U/barnyard-0/results/episode_0000/observations.zip) |

两个 HTML 文件自带图片。请在 GitHub 文件页下载原文件并用浏览器打开。仓库网页可能无法预览大文件。

## 任务与版本

任务给定一张无框的目标实例 RGB 参考照片。无人机在未知户外场景中利用前、左、右、下四路 RGB-D 与位姿开展搜索、复核目标实例并进近停止。这里重点研究**恢复参考构图**。离线问答没有向模型提供目标类别、真值位置、文件名、历史选择或推荐动作。

| 项目 | 记录 |
| --- | --- |
| 数据版本 | v1，独立分支 `experiments/barnyard-0-offline-v1`。本版本目录保留下载时的文件名和校验值，新一轮实验应另建版本目录。 |
| 历史代码 | [007ae17653cdf015ac6f51f671f060bee4d488ec](https://github.com/554773162/SimpleUAV/commit/007ae17653cdf015ac6f51f671f060bee4d488ec)。已逐文件核对该版本的执行脚本及源码与历史冻结副本一致。 |
| 原始飞行 | `full`，Qwen3.6-35B-A3B-FP8，原生函数调用，32,768 token 上下文，SAM ViT-B 与 RGB 直方图。 |
| 飞行状态 | **中断**。第 67 轮已保存观测，随后遇到 HTTP 400。共 68 组观测（0–67）和 67 条决策记录（0–66）。含 29 条决策无效记录。没有最终 STOP 或整集成功率。回放页的“运行中”是生成当时的快照，以 [flight.log](SimpleUAV-calibration-test-qa1lxO7U/flight.log) 和 [status.json](SimpleUAV-calibration-test-qa1lxO7U/status.json) 为准。 |
| 离线测试 | 同款模型，独立中文自由问答，温度 0，关闭思考模式，生成上限 512 tokens。41 次回答均来自同一条轨迹，含换序复测，不能当作 41 集导航。 |

## 怎样读三组实验

| 实验 | 输入和次数 | 可以观察到什么 |
| --- | --- | --- |
| E1 · 判断当前取景 | 参考图加当前四路未标记实拍。7 轮加 2 次相机倒序，共 9 次 | 原顺序下第 11、13、16 轮主动提到过近。第 30 轮看到了右视候车亭，但主要依建筑朝向解释构图偏差。仅回答“不适合”不能说明识别了尺度问题。 |
| E2 · 选择下一动作 | 6 次历史航点测试与 10 次补充 Mark 测试，共 16 次 | 第 13 轮历史航点组选 W118。保持补充组动作不变、循环轮换编号后，分别有 1 次左后上移、2 次转向、1 次前上移。第 30 轮历史航点组选 W239，区别于当时实际执行的 W237。 |
| E3 · 比较真实视角 | 两组近似同向的远近实拍各正反排列一次，另有 4 组混合视角各 3 次，共 16 次 | 近似同向的 4 次回答都选择能看到更多场景的画面。混合组同时改变距离、方位和内容，不能单独归因于尺度。 |

**如何核对一个行动预期。** 在结果表找到 `E2_13_recorded`。模型想后退并看见建筑正面。对照历史第 13 轮的 W118，原程序确实飞到该航点。查看第 14 轮，机头已左转约 119°，前视主要是道路，候车亭在左视，谷仓在右视。这个例子表明，选到可以拉开距离的航点后，还要考虑到达时相机朝向。

补充组的三个平移航点等长 6 米，组内爬升量相同，另有一个原地转向选项。用当轮深度做整段和起步 0.2 米检查。历史控制器先转向再重取深度，预检与真实结果可能不同。第 13 轮 W118 的静态起步检查未通过，历史飞行却已到达。**没有实际执行记录的补充航点只用于离线选择分析。** 三次回答仅返回编号，第 11 轮补充组有一次解释达到生成上限，详见 `verified.json`。

## 文件索引

### 原始飞行目录 `SimpleUAV-calibration-test-qa1lxO7U/`

| 文件 | 内容与用途 |
| --- | --- |
| [commit.txt](SimpleUAV-calibration-test-qa1lxO7U/commit.txt) · [source-manifest.json](SimpleUAV-calibration-test-qa1lxO7U/source-manifest.json) | 历史 Git 提交号与冻结源码清单。可回查该次控制器、模型调用和航点绘制代码。 |
| [tasks.json](SimpleUAV-calibration-test-qa1lxO7U/tasks.json) · [run-settings.json](SimpleUAV-calibration-test-qa1lxO7U/run-settings.json) | 单集起点、参考图相对路径、离线标注及导航、模型、建图参数。用于理解实验条件。机器路径和服务参数已经移除，无法直接充当本机启动配置。 |
| [check.json](SimpleUAV-calibration-test-qa1lxO7U/check.json) · [status.json](SimpleUAV-calibration-test-qa1lxO7U/status.json) · [flight.log](SimpleUAV-calibration-test-qa1lxO7U/flight.log) | 启动前检查、终止状态、逐轮简报和 HTTP 错误。检查通过不等于整集完成。 |
| [replay.html](SimpleUAV-calibration-test-qa1lxO7U/replay.html) · [rounds.csv](SimpleUAV-calibration-test-qa1lxO7U/rounds.csv) | 四路图重绘的航点、轨迹、模型理由、状态、轮前轮后距离。标注点距离只作离线分析。 |
| [waypoint-audit.csv](SimpleUAV-calibration-test-qa1lxO7U/waypoint-audit.csv) | 第 0–46 轮的历史检查快照，对照有无失败方向记忆时的候选、投影及首段通行情况。 |
| [height-audit.csv](SimpleUAV-calibration-test-qa1lxO7U/height-audit.csv) | 第 0–52 轮的高度检查快照，分解指令、转向、控制观测、制动和轮间的高度变化。NED 的 z 正方向向下。 |

### 本回合原始记录 `SimpleUAV-calibration-test-qa1lxO7U/barnyard-0/results/episode_0000/`

下列文件保留原始字节。JSONL 每行一个 JSON 对象，工具、决策、模型与观测按零起始的 `iteration` 关联。工具调用与决策之间可能一对多。运动日志按时间顺序结合轨迹的决策起止事件读取。

| 文件 | 内容与用途 |
| --- | --- |
| [observations.zip](SimpleUAV-calibration-test-qa1lxO7U/barnyard-0/results/episode_0000/observations.zip) | 共 408 个成员。每轮以四位数字命名目录，含 `front.jpg`、`left.jpg`、`right.jpg`、`down.jpg`、`depth.npz` 和 `cameras.json`。RGB 为 512×512，深度为 256×256，按相机名读取。相机记录含 NED 位置、xyzw 四元数、视场角和时间戳。 |
| [tools.jsonl](SimpleUAV-calibration-test-qa1lxO7U/barnyard-0/results/episode_0000/tools.jsonl) | 150 条事件，包含实际发布的 Mark、场景判断、建图、校准、实例绑定等。用 `event` 与 `waypoint_id` 回查动作来源。 |
| [decisions.jsonl](SimpleUAV-calibration-test-qa1lxO7U/barnyard-0/results/episode_0000/decisions.jsonl) | 67 条记录，含模型决定或空值、实际执行、传感器质量与耗时。区分模型选择、指令发出和真正到达。 |
| [model.jsonl](SimpleUAV-calibration-test-qa1lxO7U/barnyard-0/results/episode_0000/model.jsonl) | 70 条模型响应，包含阶段、尝试序号、提示版本、工具参数和 token 统计。 |
| [trajectory.jsonl](SimpleUAV-calibration-test-qa1lxO7U/barnyard-0/results/episode_0000/trajectory.jsonl) · [motion.jsonl](SimpleUAV-calibration-test-qa1lxO7U/barnyard-0/results/episode_0000/motion.jsonl) | 1,506 条连续位姿事件及 1,274 条运动控制记录。用于复核转向、深度检查、速度指令、制动和位移。 |
| [initialization.json](SimpleUAV-calibration-test-qa1lxO7U/barnyard-0/results/episode_0000/initialization.json) | 请求起点、实际出生位置和初始稳态误差。 |
| [calibration-0001.jpg](SimpleUAV-calibration-test-qa1lxO7U/barnyard-0/results/episode_0000/calibration-0001.jpg) · [calibration-0002.jpg](SimpleUAV-calibration-test-qa1lxO7U/barnyard-0/results/episode_0000/calibration-0002.jpg) | 两次校准的区域编号叠加图。须结合工具日志的校准模式解读，不能直接当作真值。 |

### 离线目录 `Barnyard0-offline-7Isa6CUG/`

| 文件 | 内容与用途 |
| --- | --- |
| [report.html](Barnyard0-offline-7Isa6CUG/report.html) | 41 次模型回答、实拍、候选、动作效果和历史对照。可展开每次原始提问。 |
| [results.csv](Barnyard0-offline-7Isa6CUG/results.csv) | 每行一次请求。`test` 是唯一标识，`choice` 是模型返回的编号，`command` 或 `chosen_image` 给出实际含义。`response` 保留回答，`finish` 是文本生成结束原因，和无人机 STOP 无关。 |
| [evidence.zip](Barnyard0-offline-7Isa6CUG/evidence.zip) | 41 份 `design/<test>.json` 记录提问、图片顺序和选项映射，41 份 `responses/<test>.json` 记录生成设置、输入哈希、模型返回和耗时，`marks/` 下 64 幅为实际提交给模型的标记图副本。已移除本机服务调度字段。 |
| [inputs/ref.jpg](Barnyard0-offline-7Isa6CUG/inputs/ref.jpg) · [原始参考 PNG](reference/000000_rgb.png) | 前者是模型收到的 JPEG，后者是采集原图。其余 `inputs/13-front.jpg` 这类名称对应原始观测包中的 `0013/front.jpg`。 |
| [provenance.json](Barnyard0-offline-7Isa6CUG/provenance.json) | 参考照片、代码提交、已完成决策帧的位姿、RGB-D 时间差与图像哈希，供追溯输入来源。 |
| [audit.json](Barnyard0-offline-7Isa6CUG/audit.json) · [history-check.json](Barnyard0-offline-7Isa6CUG/history-check.json) | 回到历史机位的可见性、航点与短段检查，以及离线选择、真实执行编号和航向变化的对照。 |
| [pair_geometry.json](Barnyard0-offline-7Isa6CUG/pair_geometry.json) | 第 12 轮右视与第 13 轮前视、第 15 轮右视与第 16 轮前视的光轴角差、位移和中心深度。 |
| [score_notes.md](Barnyard0-offline-7Isa6CUG/score_notes.md) · [verified.json](Barnyard0-offline-7Isa6CUG/verified.json) | 实验读数口径、局限及报告自检结果，包括缺少解释与文本截断的记录。 |

## 下载与核验

使用 Git 仅克隆本实验分支，或在该分支下载 ZIP 后进入 `experiments/barnyard-0/v1`。以下命令只做本地文件校验。

```bash
git clone --single-branch --depth 1 --branch experiments/barnyard-0-offline-v1 https://github.com/554773162/SimpleUAV.git SimpleUAV-barnyard-v1
cd SimpleUAV-barnyard-v1/experiments/barnyard-0/v1
python3 verify.py
```

[verify.py](verify.py) 用 Python 3.10 及以上标准库核验 [SHA256SUMS](SHA256SUMS)、ZIP 成员和 CRC、观测及决策轮次，再逐条重建 41 次请求，核对输入哈希和表格回答。它不调用模型，不需要 GPU。清单覆盖本目录内除清单自身外的文件。[.gitattributes](.gitattributes) 保留原始换行与二进制内容。

本次归档只包含实验材料。Python 环境、依赖缓存、模型权重、机器专用路径、进程信息与重复源码没有打包。原始飞行副本保留在本地。
