# Source fit shadow R1

检验近场拟合前引入公开RGB网格X的位置先验。初始学习网格和源占据模型保持不变；只平移选中五格模板的X，Y、Z、相对间距、source_error及倾斜搜索开关保留。额外拟合始终不参与动作，返回原始拟合对象。原始模板采用独立副本，影子异常单独记录。

SourceFitShadow负责纯模板和比较；source_fit_shadow_policy.py在父策略初始化后安装记录器，关闭时恢复原方法，并保留450动作的SourceSceneProbe。读取的输入仅初始公开RGB和当前RGB/机器人状态/接触。每个进程只创建一个actor。

R1比较原系统最终拟合与平移后的纯CAD拟合；原系统可能额外经过学习直立先验的refit，分析时需分别检查倾斜与位置，不能只按影子置信度采用结果。后续应匹配纯拟合基线，并核验真实几何与完整闭环。

实验：experiments/2026-11-28-source-fit-shadow2-r1/，两个已知跨列世界各450步，不计benchmark样本。checks/test_source_fit_shadow.py共10项，覆盖返回对象、输入不变、门控、异常与无效跨列窗口。冻结版本对诊断隔离的BLE001及已执行测试的RUF059作局部检查豁免。记录与结果只留服务器。
