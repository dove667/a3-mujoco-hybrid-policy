# 小盒完整抓取路线的相机一致盒沿跟踪

完整评测中的小盒缺列失败，两批各实际抓到五块，但首批全部落在盒外。第一次PLACE的在线目标位置偏差12.440毫米，同一时刻初始公开RGB位置仅偏0.765毫米，盒子全程最大移动0.070毫米。固定动作回放的EEF和接触力误差均0，见 checks/small-missing-target-frame-diagnosis-r1.json。

候选继承 consistent_rim_policy，只在既有 sparse-complete 小盒路线启用新跟踪器。要求初始RGB支持单个空盒、预测容量10、实例与容量置信度至少0.95，固定场景头的20维占用概率全部不超过0.05。容量来自图像，不读取任务配置。

SmallEmptyRimTemplate复用原有刚性盒沿跟踪，保持初始容量、占用和尺寸，只更新XY与yaw。当前可见面积至少0.8、尺寸变化不超过10%、中心跳变不超过20毫米、yaw变化不超过15度。延续同一名义相机、TRANSPORT/PREPLACE_OBSERVE更新、30步缓存及每批重置，PLACE保持冻结。源区相机与抓取、接触规则不变。

四个真实factory/reset/startup/restore检查覆盖小盒缺列启用、大盒跨列保留旧跟踪、大盒dense与普通小盒不启用。405项相关检查通过；原生增益尚未验证。复现准备入口 execution/prepare_small_complete_rim8_gpu.py，计划四个已知世界的新鲜同GPU配对，共8回合。当前两批完整physical100保持原冻结actor；开发配对等待它们结束后按需运行。
