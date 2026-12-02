# 冻结基线首包直立判断

`frozen_first_packet_posture_policy:make_candidate` 在冻结的 `consistent_rim_policy:make_candidate` 上复用 `FirstPacketUprightConflict`。适用范围是公开规划出的初始空盒、显式分批且首批五块。处理同一首批格位的姿态冲突，要求几何拟合将源料判为 20–35° 已验证倾斜，同时公开 RGB 对五块的存在和直立分数通过原门限。首包接触或切换批次后停止。

模型、抓取数量、目标位姿和动作验证沿用各自基线。之前的同种子 EGL 姿态诊断与冻结失败的对照前 800 步一致，记录于 `checks/frozen-cross-first-upright-transfer-r1.json`。本候选的工厂和挂接范围用 `checks/check_frozen_first_packet_posture_startup.py` 与归档公开首帧验证。
