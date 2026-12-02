# 成组放置学习

- process_returns.py：离线过程奖励、未折扣reward-to-go与同初始化leave-one-out基线；环境真值仅生成奖励，不增加actor输入。
- signed_return_optimizer.py：训练入口实际使用的优化器。保留负计数增量后，后续丢失已装入物体可产生低至−0.325的回报；支持PPO critic或无critic的成组优势。
- initialization_audit.py：严格比较原生初始化元数据与公开机器人状态；图像允许记录在案的单级稀疏数值差异，拒绝更大场景变化。
- train_comparison.py：完整48局、源码/权重闭合、同组初始公开RGB/状态一致、原生预算与随机探索检查；统一比较终局PPO、过程PPO、带裁剪的组内相对回报。
- grouped_optimizer.py：采集计划封存的早期优化器草案。其−0.075回报下界未覆盖后续负计数潜势，实际训练入口使用signed_return_optimizer。采集运行期间保留原文件以便核对已封存清单。

本目录当前只有方法与合约测试；新48局未完成前禁止训练。所有方法使用同一初始actor和完整训练批次，模型效果必须重新执行独立原生评测。
