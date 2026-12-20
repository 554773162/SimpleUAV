# Barnyard 第 0 集 · V5 拆分选图与调整拉远航点

[SimpleUAV 7e1481c](https://github.com/554773162/SimpleUAV/commit/7e1481c9e29a132551198940c1896b815fb3f27a) · [四组设置](https://github.com/554773162/SimpleUAV/blob/7e1481c9e29a132551198940c1896b815fb3f27a/docs/stage1.md#split) · Qwen3.6-35B-A3B-FP8 · 每组最多 40 轮

[轨迹图](trajectory.png) · [四组回放与日志](#replay) · [汇总 CSV](comparison.csv) · [离线报告](index.html) · [V4 归档](https://github.com/554773162/SimpleUAV/tree/68c2c5de345613680d49b4f07e29211a4d6f6837/experiments/barnyard-0/v4)

**这次复测中，独立选图让 B、D 很快进入复核，但两组都确认了与参考照片明显不同的画面。** 调整运动让 C 确实选到了拉远航点。首次转向后，原先保留的观察方向落入了机身后方的盲区。

| 组别 | 决策轮数 | 选飞行的轮数 | 全局留图 / 可选 | 首次绕行 / 复核轮次 | 程序结果 | 航程 | 终点距参考机位 |
|---|---:|---:|---:|---:|---|---:|---:|
| [A 原混合](A.html) | 40 | 40 | 0 / 40 | — / — | 用完预算 | 97.58 m | 115.74 m |
| [B 仅独立选图](B.html) | 2 | 1 | 1 / 1 | 0 / 1 | 确认左视 | 5.19 m | 61.47 m |
| [C 仅调整运动](C.html) | 40 | 40 | 0 / 40 | — / — | 用完预算 | 109.91 m | 127.48 m |
| [D 两项均开](D.html) | 2 | 1 | 1 / 1 | 0 / 1 | 确认右视 | 5.53 m | 61.82 m |

只测试 Stage 1 的整图取景恢复。程序的 `ALIGN` 会结束本阶段，尚未进入实例建图、反向校准或最终 STOP。轮次从 0 开始。一轮内可多次调用模型，最多执行一次飞行。飞行轮按选择移动或转向统计，包含深度保护后未平移的轮次。全局留图的分母是含 KEEP 选项的全局选择次数。

![四组轨迹和机位距离](trajectory.png)

各组使用同一张参考照片、同一出生配置，起飞时距参考机位约 56.48 米。左图沿途位置来自飞行轨迹，右图为各轮执行后的机身位置。参考机位及相机方向仅在事后计算，距离本身不作为对齐判据。

**方向核对。** 从起点到参考机位，水平分量为向南 47.3 米、向东 29.3 米。A 的终点在起点以北 8.6 米、以西 71.9 米，C 的终点在起点以北 80.1 米、以东 24.2 米。C 的前六次拉远都以第 0 轮左视为方向依据。沿这张照片的反方向移动和回到参考相机位置是两个不同的几何问题。

## B 和 D 只移动了一次就确认

| 参考照片 | B 第 1 轮确认的左视 | D 第 1 轮确认的右视 |
|---|---|---|
| ![参考照片](reference.jpg) | ![B 第 1 轮确认的左视](B-aligned.jpg) | ![D 第 1 轮确认的右视](D-aligned.jpg) |

参考照片中白色小棚位于长条谷仓前，能同时看到棚体、正面墙和前方空地。B 的左视主要是成排农田与远处建筑，D 的右视主要是道路和坡地。选中相机与参考相机的光轴夹角分别为 48.6°、131.6°。这是对照原图的目视判断，未做独立人工盲评。

1. **第 0 轮。** B 提议 W2，D 提议 W1，均未直接执行。两组在交接时选择左视，随即在全局选图时再次保留同一张左视。两组都跳过了全局飞行选择，进入绕式观察，执行唯一可见的平移航点 W11，分别净移动 5.14 和 5.48 米。还有三种原地转向可选。
2. **第 1 轮。** 两组都把新左视保留为绕式观察照片。综合判断收到参考图、三个阶段的照片和当前四路实拍，共八个图像输入。局部与全局照片相同，绕式照片又与当前左视相同。此时仍可继续观察或返回重选，模型分别输出 `ALIGN(left)` 和 `ALIGN(right)`。

| D 局部与全局均为这张图 | D 绕行后保留的左视 |
|---|---|
| ![D 局部与全局均为这张图](D-local-global.jpg) | ![D 绕行后保留的左视](D-orbit.jpg) |

D 虽然打开了两项开关，却没有生成全局拉远航点的机会。B、D 的这两条轨迹不能衡量拉远策略加到拆分选图之后的收益。日志能核实每次选择及图片来源，无法从模型仅返回的选项推断其误判原因。

## C 的拉远改变了位置，也改变了朝向

A 的全局飞行选择有 40 次，出现拉远候选的有 0 次。C 有 40 次，其中 32 次提供拉远候选，共 55 个，选中 31 次。

| C 第 0 轮保留的左视 | C 第 1 轮前视 | C 第 7 轮左视 |
|---|---|---|
| ![C 第 0 轮保留的左视](C-source.jpg) | ![C 第 1 轮前视](C-forward.jpg) | ![C 第 7 轮左视](C-left-again.jpg) |

第 0 轮没有有效中心深度，[航点生成](https://github.com/554773162/SimpleUAV/blob/7e1481c9e29a132551198940c1896b815fb3f27a/src/lightning_vln/core/image_goal/stage1_marks.py#L43)使用保留照片的水平光轴构造反向和斜后方向。C 选了 W14。[控制器](https://github.com/554773162/SimpleUAV/blob/7e1481c9e29a132551198940c1896b815fb3f27a/src/lightning_vln/core/agent.py#L89)先朝向航点再平移，第一步净移动 5.19 米，下一帧前视和原左视中心方向相差 178.0°。

![相机方向与航点](direction.png)

第 0 至 5 轮连续选择拉远，各自的下一轮实拍都没有覆盖最初的左视中心方向。第 6 轮选取斜后方航点，第 7 轮左视重新覆盖原方向，画面可见农田及筒仓。全程有 30 次全局拉远能与下一轮实拍配对，其中 14 次原局部照片的中心方向落在四路视场之外。[逐轮方向核对](C-direction.csv)利用每路相机实测姿态和视场角，只检查一条方向，不判断具体地标是否可见或整幅图是否重叠。

第 20 至 24 轮，C 依次选择 W267、W282、W293、W305、W316，除 W282 为探索，其余均为拉远。五个候选距当时机身均约 6 米。机身先调朝向，随后 [实时深度检查](https://github.com/554773162/SimpleUAV/blob/7e1481c9e29a132551198940c1896b815fb3f27a/src/lightning_vln/core/agent.py#L121) 返回 `unobserved_or_near_obstacle`。五次的平移指令数均为 0，实测净位移各不足 0.10 米。这个状态也可能在已平移多次后才出现，因此以每轮指令数和实测位移一并核对。

| C 第 20 轮前视 | C 第 21 轮前视 | C 第 24 轮前视 |
|---|---|---|
| ![C 第 20 轮前视](C20.jpg) | ![C 第 21 轮前视](C21.jpg) | ![C 第 24 轮前视](C24.jpg) |

总计选择 31 次全局拉远，其中 22 次发出了平移指令。逐轮可核对 [动作与位移](C-steps.csv) 中的 `commands`、`displacement_m`、`execution` 和 [原始控制记录](C/results/episode_0000/motion.jsonl)。

| 组别 | 选中斜升 | 计划累计升高 | 对应各段实测净升高之和 | 全局缓坡候选数 | 选中缓坡 |
|---|---:|---:|---:|---:|---:|
| A | 18 | 33.45 m | 2.07 m | 0 | 0 |
| C | 5 | 9.44 m | 0.13 m | 11 | 0 |

升高统计只取选中 `ascent` 的各段，逐段用起始位置和执行终点的高度差求和，包含漂移。缓坡候选数统计全局飞行选择中带 reduced_slope 标记的航点。

## 旧轨迹同帧复测

| 第 30 轮左视 | 第 31 轮左视 | 第 32 轮左视 |
|---|---|---|
| ![第 30 轮左视](old30.jpg) | ![第 31 轮左视](old31.jpg) | ![第 32 轮左视](old32.jpg) |

V4 同一组实拍下，联合选择依次返回 `MOVE(W528)`、`MOVE(W545)`、`MOVE(W558)`。拆分后的原图选图三次均返回 `KEEP(left)`。后两张左视可见小棚，背景主要是公路和山坡。这里检验的是是否愿意保留照片供后续比较。没有执行后续飞行，不能据此判定哪种决策更有利于恢复取景。[六次请求及校验值](same-frame.csv)

<a id="replay"></a>

## 四路回放与原始记录

在 GitHub 文件页选择 **Download raw file** 后用播放器打开 MP4，或将单组 HTML 下载到本地浏览器按轮次查看。每个组的 HTML 独立包含参考图、四路实拍、航点标记和决策。回放画面采自对应轮决策之前，表中的实际位移来自执行记录。若要在离线总览中打开所有链接，请保留整个 V5 目录结构。


|组别|决策回放|逐轮明细|阶段请求|视角明细|实测耗时 / 模型请求耗时|模型调用|结果摘要|
|---|---|---|---|---|---:|---:|---|
|A| [视频](A.mp4) · [网页](A.html)|[航点与位移](A-steps.csv)|[输入与选择](A-calls.csv)|[四路相机](A-views.csv)|679.1 / 196.3 s |[42](A-verified-inputs.json)|[摘要](A-stats.json)|
|B| [视频](B.mp4) · [网页](B.html)|[航点与位移](B-steps.csv)|[输入与选择](B-calls.csv)|[四路相机](B-views.csv)|61.6 / 31.3 s |[6](B-verified-inputs.json)|[摘要](B-stats.json)|
|C| [视频](C.mp4) · [网页](C.html)|[航点与位移](C-steps.csv)|[输入与选择](C-calls.csv)|[四路相机](C-views.csv)|738.7 / 233.3 s |[42](C-verified-inputs.json)|[摘要](C-stats.json)|
|D| [视频](D.mp4) · [网页](D.html)|[航点与位移](D-steps.csv)|[输入与选择](D-calls.csv)|[四路相机](D-views.csv)|60.5 / 37.8 s |[6](D-verified-inputs.json)|[摘要](D-stats.json)|

|组别|配置|阶段|决策|实时控制|轨迹|四路 RGB-D|模型|
|---|---|---|---|---|---|---|---|
|A| [配置](A/config.json)|[stage1](A/results/episode_0000/stage1.jsonl)|[decisions](A/results/episode_0000/decisions.jsonl)|[motion](A/results/episode_0000/motion.jsonl)|[trajectory](A/results/episode_0000/trajectory.jsonl)|[观测包](A/results/episode_0000/observations.zip)|[model](A/results/episode_0000/model.jsonl)|
|B| [配置](B/config.json)|[stage1](B/results/episode_0000/stage1.jsonl)|[decisions](B/results/episode_0000/decisions.jsonl)|[motion](B/results/episode_0000/motion.jsonl)|[trajectory](B/results/episode_0000/trajectory.jsonl)|[观测包](B/results/episode_0000/observations.zip)|[model](B/results/episode_0000/model.jsonl)|
|C| [配置](C/config.json)|[stage1](C/results/episode_0000/stage1.jsonl)|[decisions](C/results/episode_0000/decisions.jsonl)|[motion](C/results/episode_0000/motion.jsonl)|[trajectory](C/results/episode_0000/trajectory.jsonl)|[观测包](C/results/episode_0000/observations.zip)|[model](C/results/episode_0000/model.jsonl)|
|D| [配置](D/config.json)|[stage1](D/results/episode_0000/stage1.jsonl)|[decisions](D/results/episode_0000/decisions.jsonl)|[motion](D/results/episode_0000/motion.jsonl)|[trajectory](D/results/episode_0000/trajectory.jsonl)|[观测包](D/results/episode_0000/observations.zip)|[model](D/results/episode_0000/model.jsonl)|

[汇总表](comparison.csv) · [CPU 测试日志](cpu-tests.log) · [校验清单](SHA256SUMS)

- 共 84 轮，336 路次 RGB-D。各组四路实拍、深度、位姿和决策轮次均能逐轮关联。离线重建 96 次请求，均与实际发出的请求内容哈希一致。最长的有效 RGB 与深度时间差为 93.00 毫秒。请求耗时含服务等待，推理服务共享，不能单从耗时差推断接口效率。
- C 首次执行在完成第 0 至 9 轮后遇到前视 RGB 与深度时间差 105.002 毫秒，原程序终止。[中断日志](interrupted/C/run.log) 和 [中断轨迹](interrupted/C/results/episode_0000/trajectory.jsonl) 单独保留。表中 C 来自原配置独立重跑目录 C2，时间差限制仍为 100 毫秒。
- 每种配置只计同一集的一次完整运行。未做多场景成功率或人工盲评统计。


## 版本与文件说明

- 归档分支为 `experiments/barnyard-0-stage1-v5`，以 [本次实测源码](https://github.com/554773162/SimpleUAV/commit/7e1481c9e29a132551198940c1896b815fb3f27a) 为父提交，版本号记在 [SOURCE_COMMIT](SOURCE_COMMIT)。A 为原混合接口，B 打开 `split_observation`，C 打开 `scale_motion`，D 两项都打开。其余实验设置一致。CPU 测试 329 项通过。
- [A](A/) · [B](B/) · [C](C/) · [D](D/) 各自包含配置、请求计时、启动与仿真日志。[C 首次中断](interrupted/C/) 包含 10 轮，未并入正式结果。原始文件中的 C2 对应本目录的 C。模拟器由测试程序在回合结束后关闭，回合是否完成以 `run.log` 和 `results/summary.json` 为准。
- 每个 `results/episode_0000/` 均按原文件保存。`stage1.jsonl` 记录各阶段选项、照片来源和模型选择，`model.jsonl` 保留模型响应，`decisions.jsonl` 包含实际执行结果，`motion.jsonl` 记录控制与深度检查，`trajectory.jsonl` 记录位置，`initialization.json` 记录出生状态。`observations.zip` 逐轮存放四路 RGB、深度和相机参数。四组的参考照片与 [reference.jpg](reference.jpg) 一致。
- [旧轨迹同帧复测](same-frame/) 另存 6 次模型请求的输入说明、响应和结果，不计入正式闭环。原始取图见 [V4 混合组](https://github.com/554773162/SimpleUAV/tree/68c2c5de345613680d49b4f07e29211a4d6f6837/experiments/barnyard-0/v4/v1_then_observe/results/episode_0000)。
- 归档配置省略本机服务地址、端口和数据集路径，运行辅助日志中的本机根路径替换为 `$RUN_ROOT`。原始回合目录内的文件未改动。进入本目录后运行 `sha256sum -c SHA256SUMS` 可核验所有归档文件。
