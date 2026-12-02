# 共享源图块占用模型

先以冻结SourceGridReader从公开前视/左腕RGB预测源网格端点，再用名义相机与CAD投影采样80个16×32 RGB图块。29,513参数CNN对所有图块共用，不输入格子、任务或场景ID。低于95%裁剪可见率的槽位返回0.5不确定概率。

训练入口train_slot_presence.py。完整配置、两档最优checkpoint和曲线在experiments/2026-11-28-source-slot-classifier-r2；reader与保存结果逐值核对见checks/source-slot-training-verified-r1.json。模型由训练validation选定；保留完整复测初始图像只作后续离线检查，100/100掩码正确，见experiments/2026-11-28-source-slot-preserved-repeat-r2/result.json。dataset test RGB未读取。

runtime不导入source_inventory_labels。其真值仅用于checks离线计分，预填物从源库存标签中扣除。图块只表达存在性；姿态、抓取和目标空间由其他组件处理。闭环收益以local-source-factorial16-r1为准，尚未采用新权重。
