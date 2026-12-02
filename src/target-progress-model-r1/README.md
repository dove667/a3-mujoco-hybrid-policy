# 视觉进度头首批试训

这组实验验证旧目标场景编码器能否从搬运后的公开 RGB 估计盒内数量。模型不参与当前 actor。完整100回合的数据采集仍在运行。

## 输入与冻结快照

输入仅 front、left_wrist RGB，复用冻结的 target-scene-supervision-r2 编码器，输出64维特征与双盒概率。seed、task及仿真物理信息不进入前向计算。物理 contained/native-valid 数量仅作离线监督。

首批快照588帧，449训练、139验证；来自26个已完成历史回放和15个终局补拍。全局seed按8/2分组，验证当前只有6个不同回合。此时全部为单目标盒，没有双盒泛化证据。corpus.json、features.pt及输入SHA保存在 experiments/2026-11-28-progress-count-head-pilot-r1。

## 方法与结果

4484参数计数头，学习率.001/.0003，各2000步、batch128、AdamW weight_decay=.01。按训练数量频次倒数采样。选模分数为验证contained MAE加valid MAE；每个学习率只保留一个best权重，不保存优化器和续训点。

R1给训练时恒定的特征仅设置1e-3标准差下限，导致验证激活最大放大到2255.7个标准差。R2只改变归一化：屏蔽训练时恒定特征，其他特征截断在8个标准差内。冻结快照、初始化、采样、模型和优化器相同；R1失败结果保留。

| 版本 | 验证盒内数量MAE | 验证原生有效数量MAE |
| --- | --- | --- |
| R1 | 8.0752 | 2.1927 |
| R2 | 1.8636 | 1.7872 |
| 仅预测训练标签中位数 | 3.9065 | 3.8705 |

R2选择lr=.001、step800；25/65特征保留。RGB运行时与缓存预测最大差5.72e-6。两个快照外开发画面盒内真值10/8，预测7.90/7.39；其中一个seed在其他训练场景出现，不能将两者都称为新seed测试。

MAE改善尚不足以支持放置完成判定：盒内数量四舍五入正确率21.6%，有效数量23.0%；验证35个原生有效数量为0的目标中，20个仍被预测为非零。验证快照参与选模，后续需要全新世界闭环验证。

## 数据缺口与继续位置

这批588帧没有 contained>upright 的倾斜样本，24个目标帧存在 upright>valid 的差距。原生有效性还依赖释放、速度等时序条件。应补充搬运后、释放后及失败倾斜的精确同步监督，分别核对几何占用与动态稳定性。随后从相同时间点的原始离线标签恢复物理容量，仅用于诊断：139个验证目标帧仅3个原生满盒。按预测有效数量>=真实容量-.5，2真阳性、2假阳性、1假阴性、134真阴性；容量识别器未参与这项诊断。不能据此接入完成判断，也不能通过task元数据给模型提供容量。

结果与检查：
- checks/progress-pilot-normalization-diagnosis-r1.json
- checks/progress-pilot-label-observability-r1.json
- checks/progress-head-pilot-r2-verified-r1.json
- checks/progress-head-training-baselines-r1.json
- checks/progress-pilot-geometry-and-fullness-r1.json

源文件分工：prepare_progress_pilot.py冻结引用并缓存特征；progress_count_model.py定义编码器与计数头；train_progress_head.py训练R1。修正版在相邻target-progress-model-r2中，旧版本和结果不覆盖。

复现训练需要从相同输入创建新实验目录，训练入口会拒绝覆盖既有result.json。设置PYTHONPATH包含checks、src/process-evaluation-r1、src/target-scene-supervision-r1及两个target-progress-model版本。训练使用既有项目Python；不会新增RGB副本。
