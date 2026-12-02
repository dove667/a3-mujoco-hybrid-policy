# 源区姿态门限的候选校准

三个工厂继承 target_instance_fallback_policy：control=.98、candidate=.95、probe=.70。只改变各actor自身variable geometry helper的条件upright阈值，并记录实际值；presence .95、几何、接触力/开度/滑移守卫、权重与动作预算保持。无helper的分支不变，全局类默认值不变。

四项实例隔离与生命周期检查通过，.95工厂在已知稀疏大盒107的真实公开初始输入上完成startup。已启动下述原生开发对照，尚未采用。validation中.95虽然与.98同为零观察误接受，但不足以保证新的闭环运行可靠；需要先检查原计划每包的presence与upright最弱位置，再做独立配对。

随后根据完成子集的公开packet最弱分数注册了 calibrated-posture8-r1 开发对照：两失败、两保留成功世界，两阈值.98/.95，GPU7运行中，326+1预检通过。make_probe .70未进入本轮原生实验。完整100局候选仍使用原冻结阈值。

开发8局现已闭合：control2/4、28/40，candidate3/4、38/40；四组初始三路RGB一致，获益178的动作首差在52步，公开最弱姿态概率.957871。见checks/calibrated-posture8-final-r1.json与process-r1.json。组合完整100评测在途，尚未采用。
