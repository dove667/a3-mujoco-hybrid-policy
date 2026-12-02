# 源位置条件姿态模型

共享29,513参数CNN，输入为公开正面RGB中按学习网格与名义相机/CAD投影的16×32图块，不输入位置编号或任务ID。它只学习源位置有饼干时的直立程度，缺失位置不进入损失。运行时必须联合独立的存在性判断使用；输出为类别平衡训练分数。

使用既有basic训练/验证1120/280上下文，训练59700直立、3580倾斜位置，验证14880/920；全局种子隔离，原dataset test RGB未读取。以冻结存在性模型初始化，重新初始化末层并微调整个小CNN。比较学习率.0003/.0001，各2000步、batch256（128直立/128倾斜）、AdamW weight decay .01、亮度.8..1.2，按验证平衡BCE选择.0003/step2000。

选中模型验证BCE .06135。门限.98接纳13615/14880直立位置，920倾斜位置中无误接纳；门限.85接纳14429直立、误接纳4倾斜。280个真实运行时reader输出与保存验证分数逐值一致。验证结果不替代闭环评测，当前actor尚未接入。

训练与模型：experiments/2026-11-28-source-slot-conditional-posture-r2。run.sh及inputs.sha256保存入口与数据、源码、初始化哈希；每个学习率仅保留选中点，selected.pt为硬链接，不保存optimizer，整个实验约2.3MB。R1导入路径不完整、0训练步，失败尝试保留，R2只补全分析模块路径。

运行时conditional_posture_reader.py不导入离线标签模块；公开观测只读取front、left_wrist，投影有效度不足时返回.5。训练脚本中的真值仅用于离线监督。检查见checks/verify_conditional_posture_training.py及checks/source-slot-conditional-posture-training-verified-r1.json。已知源组分数对照用实际初始request/已保存计划，见checks/conditional-posture-known-source-scores-r2.json；R1手写大盒窗口为探索记录，已由R2替代。
