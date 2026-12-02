# 几何数量分布试训

目的：R2回归头取整计数正确率21.6%，33个几何空目标有21个误判非空。本组测试输出离散数量概率能否改善精确计数。输入仍为同一冻结RGB编码器的65维特征、同一588帧快照和训练统计量，不加入GT容量、task或seed。

模型为65→64→42，两个目标各21类（0..20），共6954参数；当前快照实际全部单盒。使用contained数量标签，损失为分类CE加平方CDF误差，保持邻近数量的顺序信息。原生有效计数没有作为本模型的监督。归一化、batch128、按数量倒数采样、种子20261128、AdamW wd=.01及2000步沿用首批试训，比较lr=.001/.0003。按验证NLL选模，只有各LR一个best权重，selected为硬链接。

结果保存在 experiments/2026-11-28-progress-distribution-pilot-r1。选中lr=.0003、step1000：139个验证目标的MAP计数正确率74.10%，MAP MAE1.489，期望数量MAE1.875；33空目标中5个MAP非空。20个置信度>=.9的目标仍有2错，不能直接作为控制置信度阈值。

两个不在冻结快照中的稀疏失败画面反而明显退步：真实contained10/8，MAP均15，概率.627/.709，期望11.61/12.60；R2回归对应7.90/7.39。训练contained只有0/5/10/15/20，验证唯一count2不正确，说明需要非整包、稀疏失败和倾斜数据覆盖。该模型不采用、不接入actor，不视作benchmark增益。

- progress_distribution.py：几何计数分布与统计。
- train_geometry_distribution.py：冻结快照的两个学习率试训。
- public_geometry_count_reader.py：只读公开front/left_wrist RGB；输出两个实例的几何计数概率及双盒概率。
- checks/verify_geometry_distribution_pilot.py：缓存与RGB运行时一致性、无关元数据隔离、分组校准和两张失败探针。
- checks/progress-distribution-pilot-verified-r1.json：完整结果；最大概率差1.13e-6。

训练输入由实验plan.json/inputs.sha256固定，已完成result.json拒绝覆盖；重新试训需建立新目录。PYTHONPATH需要checks、src/target-progress-model-r2和本目录；RGB验证额外需要src/process-evaluation-r1、src/target-scene-supervision-r1及src/target-progress-model-r1。全部在服务器项目环境执行。
