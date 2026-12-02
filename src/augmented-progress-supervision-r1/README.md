# 动态数量监督的数据对照

prepare_augmented_progress.py 核验20个采集上下文、所有图像SHA、原生标签一致性、公开姿态来源和全局seed隔离。合并保留数据2367帧与新增960帧，共3327帧；训练2687、验证640。真实评测当前使用的seed全部排除。features.pt 由原冻结RGB编码器生成，RGB保留原路径。

train_augmented_progress.py 进行 retained/augmented × LR .001/.0003 四组CPU对照。每组2000步、batch128、相同warm head与冻结归一化，使用训练总数量逆频采样及CE+CDF损失。最佳模型按旧/新两个验证域的平均modal MAE选择，NLL打破平局。仅保留四份最佳head和selected硬链接，无optimizer或续训点。

实验2026-11-29-augmented-progress-head4-r1已完整结束。加入新数据的两个head在新验证域MAE约3.5，旧验证域MAE从约1.7恶化到2.15；两组各有3/12 count6正确，真实小盒140录像仍数错。预注册选择保留retained .001组，所有模型均未接入actor。checks/augmented-progress-head4-final-r2.json复算保存权重、预测及归一化；早期审计的原执行源码保存在实验audit-source-r1.py，避免覆盖已记录SHA。
