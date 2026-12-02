# 中后批源窗口重观测

`late_source_overview_policy:make_candidate` 基于冻结的 `consistent_rim_policy:make_candidate`。候选在小盒的显式批次路线中，用一次额外空手观察恢复同一源窗口。运行入口继续接受原有公开观测和任务提示。

当同一未抓取窗口两次因多视角近场不可观测而恢复，控制器在 SELECT、手指无接触、当前账本无已抓取项且有先前已完成批次时，检查一次抬升 40 mm、沿世界正 Y 平移 80 mm 的观察路径。路径检查使用公开盒姿态、名义 CAD、IK 和实际 FK 扫掠。控制器用既有 SOURCE_OBSERVE 跟踪路径，接触、计划改变或超过 80 个控制步时进入原有恢复。到达后以保留的初始公开源网格刷新当前 RGB，再回到原有选组、对准和试提流程。模型、置信门限、目标批次和释放检查沿用冻结基线。

`checks/check_late_source_overview_hook.py` 验证真实工厂、归档输入上的启动一致性、重复拒绝和触力门限，以及用封存到达姿态与 RGB 驱动的刷新交接。回执在 `checks/frozen-late-sparse-overview-hook-r1.json`。检查中的重试账本由归档数据重建，物理闭环另行验证。
