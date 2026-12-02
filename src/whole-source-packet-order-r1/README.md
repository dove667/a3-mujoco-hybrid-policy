# 整组源包顺序

只在原有可变源料分支已由公开RGB确认单个空目标盒、完整源库存时尝试重排。模型、源饼干身份、目标格位、姿态与接触门限保持原样。当前仅用于开发对照，默认发布未更换。

- whole_packet_order.py：对已选包长与连续目标空段做完整分配；原顺序可行时保留，没有整包解时返回None。
- whole_packet_operations.py：调用既有入场判定，再将整包解映射到原名义目标格位；无解或原计划已无拆包时保留原计划。
- whole_packet_policy.py：在单次start期间临时绑定新规划器，finally恢复原绑定；继承保留源网格版本。每个原生回合独立进程，禁止同进程并发启动多个actor。

原actor为retained_grid_policy:make_candidate，候选为whole_packet_policy:make_candidate。初始动作可能因第一包数量改变而不同。当前接入范围保持单空盒；多盒与预填充继续由现有主系统处理。

检查入口：checks/test_whole_packet_order.py、checks/test_whole_packet_operations.py、checks/verify_whole_packet_order.py、checks/probe_whole_packet_start.py。准备入口execution/prepare_whole_packet4.py生成四个相同世界的候选，与保留网格父实验对应案例配对。
