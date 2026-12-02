# 单目标小盒神经载荷位姿

继承公开实例回退系统，将现有NominalNeuralPayload接入标准小盒控制叶节点。R2要求初始公开场景预测只有一个目标且概率≥.95，绑定真实controller，reset/close恢复自身hook。接触、开度、滑移守卫保留。

开发CPU原生对照standard-payload8-cpu-r1：1/4、17/30到2/4、21/30；未独立采用。组合完整评测在途。实际启动和回归检查见checks/test_standard_payload_scope.py及smoke_standard_payload_startup.py。
