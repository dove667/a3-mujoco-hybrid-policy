# 整合策略的占列搬运余量

工厂 `frozen_integrated_fill_policy_r3:make_candidate` 复用整合二版和 12 毫米占列搬运余量。控制器只在已确认的空大盒显式分批路线装入余量逻辑，运行时由原组件检查实际抓持数量、目标锚和已释放相邻列。放置及开爪继续使用各自原有条件。独立搬运对照见 `checks/frozen-cross-transport-native6-r1-final.json`。
