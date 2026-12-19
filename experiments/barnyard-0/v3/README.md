# Barnyard_test 第 0 集 · Stage 1 取景日志

[测试代码 30ef642](https://github.com/554773162/SimpleUAV/commit/30ef642f706694ecbba2d58a7a7ca0eeeb5ee27a) · [四阶段协议](../../../docs/stage1.md) · Qwen3.6-35B-A3B-FP8

这里保存从原始出生位重跑至 40 轮预算耗尽的完整日志。先前中断的 21 轮未并入。累计航程 106.38 米，无碰撞，结束于全局阶段。未进入绕式或综合判断，未开放 ALIGN。

| 文件 | 行数 | 核对方法 |
|---|---:|---|
| [stage1.jsonl](stage1.jsonl) | 41 | 按 request 查看 phase、可见航点、选项及 choice。同一 iteration 可以有多次请求。 |
| [decisions.jsonl](decisions.jsonl) | 40 | 每轮一条。查看所选航点、执行反馈、航程 travel_m 和净位移 displacement_m，距离单位为米。 |
| [trajectory.jsonl](trajectory.jsonl) | 1120 | 以 decision_observation 和 decision_end 界定每轮，用两端 position_ned_m 的三维欧氏距离复核净位移。 |
| [motion.jsonl](motion.jsonl) | 958 | 498 条深度检查和 460 条平移命令执行记录。按行对应轨迹中依次筛出的 control_observation 和 command_completed 事件。 |

第 32 轮先在 [第 33 次请求](stage1.jsonl#L33) 选择 KEEP(left)，再在 [第 34 次请求](stage1.jsonl#L34) 进入 global 并选择 MOVE(W170)。两次请求对应 [同一条执行记录](decisions.jsonl#L33)。第 36、37、39 轮选择了 reframe 航点。

开始和结束位置采用世界 NED 坐标，第三轴向下为正。深度保护中断时可能已经平移过，核对时请结合 control_commands 和轨迹位置。
