# 当前与初始目标使用同一相机投影

前一版盒沿跟踪在同GPU六例开发对照中由2/3、45/50提高到3/3、50/50。新缺列成功经精确回放和240步撤手仍保持20块，抬升约.12465m。但运行时首次PLACE位置误差仍10.27mm，盒体最大移动11.32mm，不能把保存图像的.35–1.34mm精度归给在线模块。

原因已定位到投影输入：初始目标由公开机器人名义相机计算，在线回调却拿到了旧视觉分支经源区拟合修正的相机。同一张公开图像只改变相机参数，目标XY差10.559mm；检查原文checks/rim-camera-projection-frame-final-r1.json。修正参数来自源区视觉，不是环境真值。

## 单一变更

- consistent_rim_camera.py：原_fit_boxes继续接收原源区相机；只有盒沿tracker使用与初始目标一致的名义相机。
- consistent_rim_policy.py：继承前一版，恢复原rim hook后安装上述桥接，阈值、缓存和源/抓取/接触/PLACE冻结均不变。
- 相机来自NominalVision的独立公开机器人模型，以observation.state计算，不读取正在运行的环境。

两项新投影隔离检查及17项原组件检查通过，确认源区相机不被覆盖、SOURCE/PLACE阶段不调用新相机提供器。四个真实factory/reset/startup/restore验证通过；缺列/跨列启用，dense/small不启用。

## 在途试验

experiments/2026-11-29-consistent-rim6-gpu-r1在GPU6、3072MiB、六并发运行三个已知世界的fresh配对。control是上一版RimR1，candidate仅改相机投影输入。389策略+1构造预检通过，原生预算不变。全部权重相同，未启动完整100，未采用。

闭合后复用checks/audit_public_rim6_gpu.py写入新审计文件，并检查首次apply事件的projection_frame。随后精确回放检查实际PLACE误差、目标运动与240步撤手，最后才做全新种子的完整physical100和独立复测。
