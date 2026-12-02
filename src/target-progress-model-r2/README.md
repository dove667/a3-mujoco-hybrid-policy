# 视觉进度特征归一化修正

R2屏蔽训练快照中std<1e-3的特征，其余标准化值截断至[-8,8]；统计量只用训练数据。模型、输入快照与超参数沿用R1。旧版本及负结果保留。

- progress_feature_transform.py：训练与推理共用变换。
- train_progress_head_r2.py：相同两个学习率的受控试训。
- progress_count_reader_r2.py：公开RGB推理，输出盒内/有效数量及特征支持域越界比例。此比例尚未校准为置信度。

完整方法、数值、数据缺口和复现约束见 ../target-progress-model-r1/README.md。selected.pt保存在 experiments/2026-11-28-progress-count-head-pilot-r2。当前未接入actor。
