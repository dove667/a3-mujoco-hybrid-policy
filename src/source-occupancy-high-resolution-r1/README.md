# Higher-resolution source occupancy R1

监督学习探针将前视/左腕输入由128×96提高至256×192，隐藏层256保持，参数由2,401,040增至9,478,928。它同时改变输入细节与容量。沿用R4可复用权重、逐图类别均衡、亮度增强、batch32，LR.001/.0003各2000步，按验证balanced BCE选型。train1440/validation360按全局seed隔离；跳过test图像，不接入actor。

GPU6共享租约内完成。最佳步骤700/900，验证balanced BCE .065250/.057045，父R4 .055791。40稀疏验证上下文无正确完整库存，.95固定五块完整源计划从父308正确/2错变为301/4和302/1，可变数量计划315/5变为311/9和310/6。未采用，先保留失败证据。两率各仅保留最佳权重，selected.pt为硬链接，无optimizer历史。

训练入口train_high_resolution.py；原生RGB预处理/前后向3项测试通过。运行文件在experiments/2026-11-28-source-occupancy-high-resolution-r1/。输入、数据、结果与曲线落盘，源码/数据结束检查通过。checks/high-resolution-source-plan-validation-r1.json比较相同验证上下文，不据此声称闭环改善。

8个固定验证上下文的CPU重算与CUDA缓存最大概率差.000567/.000410，.5和.95分类均无翻转；初始2e-5数值门槛未通过。差异原因尚未单独验证，训练未显式关闭cuDNN TF32，后续若考虑部署需要完整目标推理环境重算。checks/high-resolution-source-cpu-gpu-numerics-r1.json保留原数值，未放宽检查后宣称精确复现。
