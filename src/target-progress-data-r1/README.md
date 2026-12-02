# 当前目标进度监督

本目录只保存共享采样和离线标签函数。采集入口为../target-progress-data-r2/build_progress_dataset.py，支持原始文本与既有无损gzip来源；第一版准备器的失败源码已原样归档到experiments/2026-11-28-target-progress-dataset-r1。

- progress_dataset_sampling.py：固定全局seed分组，单回合最多32个时间点，保留首尾。
- progress_physics_labels.py：离线读取物理状态生成几何容纳、直立容纳和原生有效计数；包含预填充，物理容量独立于原生quota。目标实例按(-Y,X)排序，与原目标场景监督约定一致。

这些离线函数不供actor导入。模型输入只可从原public-frames的RGB、机器人状态、EEF、力和自身历史中构造。seed、任务名、真值位姿/计数属于数据管理或监督，不能作为模型输入。

当前数据来源完整basic100复测，将全部案例作为未来模型的开发数据；80回合训练、20验证，按10个全局seed分8/2组。后续采用需新seed完整评测。只保存标签与来源引用，不复制RGB；新文件总预算10MiB。
