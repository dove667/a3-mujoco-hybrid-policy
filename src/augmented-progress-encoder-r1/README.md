# 平衡监督与视觉表征联合训练

train_augmented_encoder.py 基于已执行的 dynamic-progress-encoder-r1 训练入口建立独立快照，保留RGB输入、warm head、归一化和损失。比较 retained/augmented 两种训练数据，各使用头LR .001/.0003，encoder LR为头的0.1。两域验证数据相同，按旧/新增域平均modal MAE、再平均NLL选择best，避免样本数量较多的旧域掩盖新域退步。

3327帧实际解码预检通过；batch128、2000步、seed2026112910、每200步验证。四份best checkpoint加selected硬链接，无续训点。实验与run.sh位于 experiments/2026-11-29-augmented-progress-encoder4-r1，使用共享GPU租约，磁盘下限20GiB。模型在完整训练、保存权重复算和真实录像诊断之前不接入actor。

四组已结束并释放GPU7。预注册选择augmented .001@1800：旧验证域82.76%正确、新域16.67%；count6 3/12。原真实6块录像在200步仍高置信预测5，所有模型不接actor。审计与冷诊断分别保存于 checks/augmented-progress-encoder4-final-r1.json 和 checks/augmented-progress-encoder-small140-diagnostic-r1.json。
