# 按实际可用时刻建立公开夹持参考

R1已知对照均5/10、893步且所有动作相同，没有retain事件。抬起末尾的held拟合可能尚未可见；进入TRANSPORT后刷新才出现高置信结果。R1缺少采集/拒绝日志，同时离线655参考也早于实际可用时刻。

R2保留既有contact/count/width/clamp条件，参考只来自measurement_current=true、age_steps=0、pose_conf>=.8、count_conf>=.6的公开拟合，已有slip>4mm不接受。LIFT转TRANSPORT时尝试采集；如果不满足，允许接下来3次调用内、距当时公开EEF位置5mm内的首个合格拟合。离开空间或时间窗后关闭，不能回去再采。记录逐次拒绝理由、参考时间、拟合ID与原始公开图像，所有材料在服务器。

两个factory只相差纹理门槛：
- make_capture_only：保留R1的.90门槛，检验采集修正本身。
- make_capture_and_texture：.85门槛，检验按实际660参考观察到.882/.885稳定相关性的可行性。

.85来自当前开发案例，必须作为候选超参数做闭环和新世界验证。已知真实相对运动片段含目标遮挡，不能视为全面滑移校准。两侧仍只干预TRANSPORT，对PLACE/OPEN没有过滤；默认release不变。对照保留静态目标精修和源顺序候选，后续有效时需接回最强基线做完整评测。

三路known原生试验已完成（255项policy+1项constructor通过）：control5/10、capture-only5/10、capture+texture4/10，均失败、全部retain事件为0。capture-only全部动作与control一致；texture在首次参考采集之前已出现动作差，其初始wrist有60通道最多2级RGB差。只证明采集与日志修复，不证明过滤增益，不采用。详见checks/payload-reference-acquisition3-final-r1.json。texture路径的物理精确回放显示10块全部入区域但6块倾倒；它是后续放置过程诊断材料，不能归因于未生效的过滤器。
