# Transport step cap R2

在相同joint90_85公开源几何系统内，仅把TRANSPORT阶段的伺服平移步长上限从15mm限制到7.5mm。原本更慢的步长、旋转、抓取验证和PLACE不变；依据自身控制阶段，不使用场景名、TaskID或物体真值。

依据已知1401936887失败的固定动作回放：前三包稳定后，第四包TRANSPORT时夹爪先撞旧包，motor1589前接触约15.63N；随后新旧载荷也接触。第一批四块变成16..41度倾斜，等待或撤手240步均仍16/20。环境接触图只用于离线定位，actor没有读取它。

R2保留原_servo的默认speed、额外位置参数及关键字tolerance。checks/test_transport_step_cap_r2.py共7项含真实控制器回归；R1对应测试失败，R2通过。PYTHONPATH将R2置于R1之前，入口transport_step_cap_policy_r2:make_control/make_candidate。

experiments/2026-11-28-transport-step-cap-native8-r2保存四个已知世界的成对8局，完整12000步外部预算，同一源模型/门槛。包含已知成功、失败、空位误判与标准大盒；132项启动检查通过。未采用，独立泛化待后续验证。高分辨率实验权重未接入。
