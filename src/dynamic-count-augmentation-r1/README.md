# 平衡动态装盒视觉数据

collector 在独立仿真副本中改变目标饼干数量、槽位、身份和源区剩余布局，再渲染 front/left-wrist RGB。物理状态只用于离线构造与监督；本模块不进入 actor。公开关节状态来自已有训练或验证录像，两个 split 的姿态来源保持隔离。

先运行 collect_dynamic_count_pilot.py：96组图像中18组被机械臂接触扰动，valid 与 contained 不一致，所以整份 pilot 不纳入正式训练。该结果用于选择离盒更高的公开机械臂姿态。

collect_balanced_dynamic_counts.py 使用最高可用目标/源区姿态，每帧检查 valid==contained。正式20个上下文、960组双视角、约43MB；8个训练seed及2个验证seed覆盖小盒0–10、大盒0–20，各配neutral/target/source三种姿态。源区剩余10–60块独立随机化，避免通过源区数量猜目标数量。

数据和命令保存在 experiments/2026-11-29-balanced-dynamic-counts-r1。run.sh、inputs.sha256、execution.sha256 和每上下文 receipt.json 可核对执行来源。Mesa EGL llvmpipe CPU渲染，4个进程、各2线程；没有新增原生policy评测样本，也没有本地RGB副本。新作业磁盘下限20GiB。
