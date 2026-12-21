# SOPAN 的 Image-Goal 对照

先运行[原任务基线](sopan.md)，再运行本对照。原任务分支为 [repro/sopan-uavon](https://github.com/554773162/SimpleUAV/tree/repro/sopan-uavon)，本分支从其提交 b15c5fd 派生。两边各自保留源码版本、输出目录与计分条件。此实验是本文仓库的迁移设计。它评测完整的实例导航，不产生 Stage 1 的视角对齐成功率。

| 项目 | 论文原任务的独立实现 | Image-Goal 对照 |
| --- | --- | --- |
| 目标输入 | 原始目标名、大小和完整描述 | 单张无标注 RGB，按 EXIF 调整显示方向后移除元数据 |
| 语义查询 | 名称和描述编码 | 用相同编码器处理参考照片，取所有非零稠密块归一化后的均值，再归一化 |
| 物体提议和确认 | 公开目标文本与现场图像 | 参考图直接与原始现场图片、复核裁剪比较，无目标文字转写 |
| 调查选择 | 文字事实、选项和反馈 | 同样的有限选项，另附原参考图及每个选项绑定的来源实拍。每个捕获时刻和相机组合只发一次 |
| 停止 | 身份确认后距离与余量之和至多 18 米 | 同一条件改为至多 5 米，不使用目标标注点控制停止 |
| 独立评估 | 对真实目标点集的最短距离至多 20 米 | 对唯一真实实例标注点的距离至多 5 米 |

共享六个环境查询、实测语义与几何地图、调查预算、受限选择、SAM 2.1、物理控制及最多 150 个动作。两者都保留与目标无关的环境描述和地面分类。图像版按候选来源选历史图片，不引入随机图像、固定历史张数或事先指定的主体。全图均值可能偏向背景，大物体对应的边界余量可能使 5 米停止条件难以满足。这两个影响需要实飞数据验证。

## 离线检查

使用现有 SimpleUAV 回合的 trajectory.jsonl、observations.zip 和对应的参考图。第一条命令重建几何。第二条在发送前截取每路物体提议请求，检查图片顺序、像素一致性及目标文本隔离。两条命令均不连接模型或仿真器。

```bash
python scripts/sopan.py replay "$EPISODE"
python scripts/sopan_image.py audit "$EPISODE" --reference "$REFERENCE"
```

在 [Barnyard V4 存档](https://github.com/554773162/SimpleUAV/tree/experiments/barnyard-0-stage1-v4) 的 40 轮录制上，160 组请求通过输入检查。8 轮存在当前高度可达的探索前沿，32 轮没有。其中 19 轮在搜索域当前水平切片已无未知格、9 轮没有通过障碍膨胀检查的自由边界点、4 轮边界与当前位置不连通。40 轮均有至少 3 个可走的相邻格。这里沿用旧版本的实测位置，每轮只独立探测首步，不代表新策略的飞行轨迹。检查没有调用 Qwen、RADIO 或 SAM。

## 顺序运行与配对

前置资源和权限见[原任务说明](sopan.md)。原任务对照 Barnyard 0 时用 full，因为表 S3 不含该编号。可用同一分支分别新建两个输出目录。若原任务已在父提交完成，保留其目录供 compare 读取，不在新源码下接续旧版本。确认当前独占的仿真器运行 Barnyard_test，run 会复位它。以下示例使用 Bash。

```bash
MODEL_ARGS=(--base-url "$QWEN_BASE_URL" --radio-repo "$RADIO_REPO" --radio-checkpoint "$RADIO_CKPT"
            --sam-config "$SAM_CONFIG" --sam-checkpoint "$SAM_CKPT")
python scripts/sopan.py prepare --valset "$VALSET" --subset full --prompts "$PROMPTS" --output "$LANG_OUT"
python scripts/sopan.py run --output "$LANG_OUT" --scene Barnyard_test --episode 0 "${MODEL_ARGS[@]}"
python scripts/sopan_image.py prepare --dataset "$IMAGE_TASKS" --scene Barnyard_test --output "$IMAGE_OUT"
python scripts/sopan_image.py run --output "$IMAGE_OUT" --scene Barnyard_test --episode 0 "${MODEL_ARGS[@]}"
python scripts/sopan_image.py compare --language "$LANG_OUT" --image "$IMAGE_OUT"
python scripts/sopan.py summary --output "$IMAGE_OUT"
```

IMAGE_TASKS 沿用仓库单场景 Image-Goal JSON 列表。每项提供 map_name、原始数字 episode_id、goal_image、start_pose 和用于离线评分的唯一 pose。可附 info.geodesic_distance。没有该项时保留 SPL 为空。prepare 记录任务和参考图片摘要。run 的模型输入不含任务文件路径、类别名、标注点和参考拍摄位姿。

compare 检查模型与服务配置、任务来源、场景、编号、出生位姿和唯一标注点，列出未匹配原因。两侧各自报告实际动作数、碰撞、终点距离、路径长度与各自协议的成功状态。目标输入和停止半径同时变化，不能用两个 SR 的差值归因模型能力。单条样本可比较轨迹与执行记录，完整汇总需覆盖该计划的全部任务。
