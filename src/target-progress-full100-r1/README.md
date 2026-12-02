# 完整视觉进度监督试训

复用已完成的100世界2171帧原生RGB、100终局软件渲染和三条稀疏失败96帧监督。来源图像以路径引用，不复制。沿用8个train、2个validation全局种子；额外1876755004只作train。标签采用物理contained数量，包含预填充，分别保留双盒实例。

prepare_full_progress.py整理完整快照并缓存冻结视觉编码器特征；train_full_distribution.py沿用6954参数分类头、CE+CDF损失、batch128和2000步，比较AdamW学习率0.001/0.0003。归一化只用本次train特征，屏蔽std<1e-3并截断至8。每个学习率仅保存验证NLL最优权重，selected使用硬链接。新数据覆盖非五整倍数和双盒，编码器及结构固定，以检验补充监督的作用。

实验位于experiments/2026-11-28-progress-count-full100-r1。仅CPU训练，不占GPU，不接入actor；后续需与旧头在同一独立数据上比较，并做新seed原生闭环。旧588帧验证指标不能直接作为本数据的配对基线。
