# 稀疏失败进度监督补充

首批588帧无盒内倾斜，分布头在两个稀疏失败画面将10/8误判为15。本补充从已经完成的整组优先取料两个小盒失败与稳定顺序已知大盒失败中，各选最多32个保留RGB时间点，重放原始动作获取精确同帧标签。

prepare_failure_subset.py只准备三条原生失败的固定计划与源哈希；实际采集复用未改动的target-progress-data-r2/build_progress_dataset.py。输出experiments/2026-11-28-progress-failure-labels3-r1，不复制RGB、不新增原生评测，最大新增1MiB，3CPU。实际标签是否含倾斜/部分完成须在回放完成后审计，不提前假定。

三条只用于未来训练。已有全局验证seed不移动；1876755004首次纳入未来训练开发集，今后不能再将这个seed称为独立泛化测试。此前各冻结模型的快照外探针仍是原版本历史记录。

准备与采集所需PYTHONPATH为checks、execution、src/process-evaluation-r1、src/target-progress-data-r1、src/target-progress-data-r2。采集入口参数为实验目录，按原动作全程验证公开EEF/force与原生终点；只在全部对齐后写case标签。
