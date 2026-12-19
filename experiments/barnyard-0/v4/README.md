# Barnyard_test 第 0 集 · 三种 Stage 1 搜索策略复测

**本轮结论**　混合版最近距参考机位 13.90 米，但 40 轮都没有从全局观察进入绕行。纯 V1 在几乎悬停时确认对齐，对照实拍判断为误确认。V3 耗尽 40 轮预算。三组均无碰撞。

[轨迹图](trajectory.png) · [第 26 轮确认实拍](v1-r26-front.jpg) · [原始参考图](reference.jpg) · [上次 Stage 1 记录](https://github.com/554773162/SimpleUAV/tree/5057a84447d30730135ce9ce6a5703e7845e5083/experiments/barnyard-0/v3)

测试来自 [SimpleUAV f4b1f88](https://github.com/554773162/SimpleUAV/blob/f4b1f88fbf42063f6911ff98bba6e1574525c141/docs/stage1.md)。三组都从原出生位重新启动独立仿真，使用[同一张参考图](reference.jpg)、Qwen3.6-35B-A3B-FP8 和 40 轮预算。原始 PNG 的 SHA-256 为 `fd879135f9f9e04c97deddeefad32a8978490642548a8da2713ac0aab8455750`。起点的实际悬停高度略有差异。当前本机的推理服务没有启用工具解析器，示例中的 function_calling 预检返回 HTTP 400，三组均采用代码原生支持的 json_schema。请求由多个有余量的同权重服务处理。没有改导航源码、提示词或模型输出。

这里只评估整图取景。ALIGN 表示模型确认当前实拍对齐，不能直接算实例导航 STOP 成功。距离用机身 NED 位置与参考相机位置做离线三维计算，最近值取 trajectory.jsonl 全部记录，含出生和移动过程。参考机位与目标标注未用于选航点。盲评包已导出，未填人工标签。下文轮号从 0 计，曲线横轴为累计执行轮数。

![轨迹与机位距离](trajectory.png)

## 结果

| 搜索方式 | 轮数 | 模型请求 | 飞行路径 | 最近距离 | 终点距离 | 结束状态 | 碰撞 |
|---|---:|---:|---:|---:|---:|---|---|
| [v1_then_observe](v1_then_observe.mp4) | 40 | 42 | 131.25 m | 13.90 m | 19.79 m | decision_limit | 无 |
| [v1](v1.mp4) | 27 | 30 | 94.67 m | 16.36 m | 20.87 m | aligned | 无 |
| [v3](v3.mp4) | 40 | 41 | 120.65 m | 56.48 m | 88.86 m | decision_limit | 无 |

## 最值得核对的几轮

**纯 V1 的 aligned 是模型报告，这次我判为误确认。** [参考照片](reference.jpg)中候车亭在谷仓前方，挡住了部分墙面。[第 26 轮实际选中的前视](v1-r26-front.jpg)中，谷仓向左延伸，小棚在画面右侧，两者没有这种遮挡。前相机距参考机位 20.67 m，光轴夹角 65.0°。这些数据只作构图差异的辅助证据。

[第 23 轮](v1-r23-front.jpg)至第 26 轮，无人机起止位置相差约 0.027 m。四轮均无可见移动航点。用原始 RGB-D 与位姿重放，去掉受阻方向历史也仍然是 0 个。纯 V1 这时只提供 unresolved 与 align 两种回答。第 23 轮的首答和第 24、25 轮各自的首答与重试均为 align 且 scene_shared=false，校验没有通过。第 23 轮重试改为 unresolved。第 26 轮首次报告 scene_shared=true，同时给出 align。没有执行新平移来取得另一视角。[逐轮候选重建](v1-feasibility.csv) · [含重试的逐轮回答](v1.html#r23)

这说明两件可以直接从记录核对的事。无航点时，纯 V1 没有原地转向选项。连续观察近乎同一幅画面时，模型给出了不同的共视结论。单条轨迹不能确定两者的因果关系。

- 起点的参考机位方向与前视水平朝向相差约 179.5°。三组第一步均飞向前方，相似农舍出现在前视中。混合版第 0 轮的 V1 提议 W2，交接选择 KEEP(left)，随后全局观察执行 W21。两个标号对应同一个三维点。早交接没有改变第一步的方向。
- [第 30 轮前视](r30-front.jpg)中可同时看到路边小棚和农舍。第 31 轮可用 REUSE(front) 重新选择上一轮实拍，模型选择 W545。到第 32 轮，机身距参考机位约 13.9 米，[左视](r32-left.jpg)看到小棚，[右视](r32-right.jpg)看到农舍。这两张分开的图不能当成一张与参考构图一致的图。
- 混合版的 40 次全局选择中，KEEP 和 REVISIT(local) 各有 40 次可用，REUSE 有 39 次可用。模型全部选择 MOVE，其中 19 次斜升、18 次探索、3 次沿来路返回。没有选出全局代表照，所以没有进入绕行、复核，未开放 ALIGN。模型在全局阶段只返回选项，日志无法说明它为何不选 KEEP。

混合版首次保留的左视图中心深度为 285 m。[取锚点](https://github.com/554773162/SimpleUAV/blob/f4b1f88fbf42063f6911ff98bba6e1574525c141/src/lightning_vln/core/image_goal/stage1.py#L130)使用保留图中心的深度，[有效范围](https://github.com/554773162/SimpleUAV/blob/f4b1f88fbf42063f6911ff98bba6e1574525c141/src/lightning_vln/core/image_goal/framing.py#L21)要求小于 100 m。无有效锚点时，取景函数只产生侧移类候选，而[全局阶段](https://github.com/554773162/SimpleUAV/blob/f4b1f88fbf42063f6911ff98bba6e1574525c141/src/lightning_vln/core/image_goal/stage1_marks.py#L51)只从这部分保留 reframe。40 轮的 has_depth_anchor 都为 false，660 个可见航点中没有 reframe。这不排除普通移动也可以扩大视野。19 次斜升中有 9 次只发出一次平移指令，单次实际最大净爬升约 0.34 m。

V3 到第 32 轮才保留右视图，中心深度约 3.39 m。第 37、38 轮选中 W230、W238 两个 reframe 航点，两次均为 unobserved_or_near_obstacle，平移指令数为 0，实测机身位置变化仅 0.062 m、0.025 m。该状态本身不能证明碰撞。

纯 V1 在通过校验的回答中共报告 1 次 scene_shared=true。逐个从 Mark 集合去除所选点并重绘图像，确定其所在相机。仅统计原话中明确写出某路画面可见具体航点编号的语句，发现至少 5 次不符，轮号为 2, 9, 12, 18, 20。例如第 12 轮写“当前down视角可见W109”，标记实际在[右视](v1-r12-right.jpg)，[下视](v1-r12-down.jpg)未画该点。允许最相似相机与下一步航点所在相机不同，两者不同本身不计错。[逐轮核对](mark-cameras.csv)

## 原始日志和四路 RGB-D

| 策略 | 阶段选择 | 实际执行 | 位置与控制 | 模型 | 观测 |
|---|---|---|---|---|---|
| [混合版](v1_then_observe/results/episode_0000/) | [stage1](v1_then_observe/results/episode_0000/stage1.jsonl) | [decisions](v1_then_observe/results/episode_0000/decisions.jsonl) | [轨迹](v1_then_observe/results/episode_0000/trajectory.jsonl) · [运动](v1_then_observe/results/episode_0000/motion.jsonl) | [回答](v1_then_observe/results/episode_0000/model.jsonl) · [输入核对](v1_then_observe/verified-inputs.json) | [四路 ZIP](v1_then_observe/results/episode_0000/observations.zip) · [相机位姿](v1_then_observe/views.csv) |
| [纯 V1](v1/results/episode_0000/) | [stage1](v1/results/episode_0000/stage1.jsonl) | [decisions](v1/results/episode_0000/decisions.jsonl) | [轨迹](v1/results/episode_0000/trajectory.jsonl) · [运动](v1/results/episode_0000/motion.jsonl) | [回答](v1/results/episode_0000/model.jsonl) · [输入核对](v1/verified-inputs.json) | [四路 ZIP](v1/results/episode_0000/observations.zip) · [相机位姿](v1/views.csv) |
| [V3](v3/results/episode_0000/) | [stage1](v3/results/episode_0000/stage1.jsonl) | [decisions](v3/results/episode_0000/decisions.jsonl) | [轨迹](v3/results/episode_0000/trajectory.jsonl) · [运动](v3/results/episode_0000/motion.jsonl) | [回答](v3/results/episode_0000/model.jsonl) · [输入核对](v3/verified-inputs.json) | [四路 ZIP](v3/results/episode_0000/observations.zip) · [相机位姿](v3/views.csv) |

按 iteration 关联记录。stage1.jsonl 保存提案、可见航点、保留的历史视图与阶段，decisions.jsonl 保存每轮最终动作和执行反馈。model.jsonl 保留校验前的原始回答和重试。三组共 107 轮、113 次模型请求，四路共 428 张决策实拍。

trajectory.jsonl 使用 NED 米制坐标，第三轴向下为正。motion.jsonl 记录深度检查及控制指令。observations.zip 按轮次保存前、左、右、下四路 JPG、depth.npz 和 cameras.json。每组 results 下保留运行汇总，episode_0000 下的 initialization.json 和 summary.json 可核对出生位及结束状态。下载完整目录后可用 `sha256sum -c SHA256SUMS` 核验。归档版本 v4 与算法名称 V3 分开编号。

## 旧归档第 7、8 轮的同帧对照

另用旧 V1 归档各轮已有的四路实拍、Mark 及真实历史，运行新分支的六种请求条件。每轮六组图像与航点列表相同。第 7 轮 V1 及四个变体均选 W71，V3 选 W75。根据候选坐标，若到达航点，机身至参考机位的距离分别会缩短 5.8 m、增加 2.6 m。第 8 轮前五组均选 W77，V3 选 KEEP(front)。此处只重放模型选择，未执行飞行，无法单独证明哪个提示成分带来收益。[12 条响应对照](comparison.csv) · [输入与航点摘要](original-same-frame/requests.json) · [模型原始回答](original-same-frame/model.jsonl) · [逐条件结果](original-same-frame/results.jsonl)

## 回放与明细

在 GitHub 的文件页点击 Download raw file，下载 MP4 播放，或将 HTML 保存到本地后用浏览器打开，按轮次跳转。每个回放文件可独立打开。每轮使用发出决策之前的四路实拍，按当轮数据重画航点。实际位移以 decisions.jsonl 的 execution 和 trajectory.jsonl 为准。用冻结源码、保存的视觉输入和真实响应重建完整请求，核对 SHA-256。

- **混合版**　[视频](v1_then_observe.mp4)　[可跳转回放](v1_then_observe.html)　[逐轮执行](v1_then_observe-steps.csv)　[逐次选择](v1_then_observe-calls.csv)　[汇总](v1_then_observe-stats.json)　模型请求一致 42/42

- **纯 V1**　[视频](v1.mp4)　[可跳转回放](v1.html)　[逐轮执行](v1-steps.csv)　[逐次选择](v1-calls.csv)　[汇总](v1-stats.json)　模型请求一致 30/30

- **V3**　[视频](v3.mp4)　[可跳转回放](v3.html)　[逐轮执行](v3-steps.csv)　[逐次选择](v3-calls.csv)　[汇总](v3-stats.json)　模型请求一致 41/41

各组各跑一个回合，结论仅覆盖这三条实测轨迹。
