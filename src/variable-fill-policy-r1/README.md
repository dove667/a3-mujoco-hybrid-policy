# 公开视觉下的可变数量取放实验

VariableFillDiagnostic先运行现有视觉模型。只有单个高置信空目标盒、容量预测一致、缺少完整固定五块方案、可变源组能够覆盖全部槽位时，才启用新分支。其余情况沿用现有系统。目标占用来自既有20槽视觉头，源存在来自共享局部CNN；外部TaskID和源真值不参与决策。

新分支调用原legacy VisualForcePolicy，借助variable-packet-controller-r1指定每批数量、源窗口和目标槽位。公开视觉源XY先验保持；既有力、开度、试提和放置核验继续使用。五块专用持物/几何外层覆盖不作用于该分支，legacy控制器自身的RGB拟合继续按原条件运行。VariableTransfer暴露真实控制器状态和逐动作记录，保持最终动作与诊断一一对应。

7项选择门控检查及真实factory reset/start/单步检查通过。已知小盒规划[2,3,1,1,3]，大盒[4,5,1,2,2,5,1]；全量启动173项单元与1项独立构造检查通过。首次小盒CPU探针在结果JSON序列化时遇到ndarray，改为已有plain_value转换后重跑，actor代码未因此变更。

原生实验experiments/2026-11-28-variable-fill-native4-r1为同一已知seed的大小稀疏场景×原/候选，共4局，GPU5最多2并发；每局预算小6000、大12000。小盒对照0/10、17步结束；小盒候选完整6000步0/10，23次近视对齐失败，未进入CLOSE；大盒对照0/20，候选4/20、11973步结束，未通过。只读公开帧和前缀观察保留在variable-fill-small-source-visual-r1；完整4局已闭合，control与candidate均0/2通过，入盒分别0/30与4/30。见checks/variable-fill4-final-r2.json。预填、多盒、实际小数量夹持与连续放置均未完成此分支验证，不采用。

原actor的70动作近场诊断与原生轨迹逐步动作、EEF和force误差均0，直接阻塞为too few visible cookie top bands及组置信度下降；旧对齐对缺失后邻居的假设也待适配。见checks/variable-fill-small-near-failure-r1.json与experiments/2026-11-28-variable-fill-near-scene70-r2。诊断不计入通过率。

大盒首批已确认实际抓取[26..29]四块，168步精确动作前缀及额外撤手240步全程保留4块，手腕抬高125mm；公开关键帧已查看。第二批在间隙重关联和源观察阶段停滞，小盒仍未闭合抓取，当前分支不采用。物理证据checks/variable-fill-first-four-stability-r1.json。
