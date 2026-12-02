# 公开目标列几何对照

此候选检验双盒续填中的跨盒位置补偿。旧的 AdjacentWindowLaneClearance 按两个源窗口是否相邻，给放置目标添加横向偏移；双盒路由后，相邻源窗口可能送往不同盒子。

两角色均沿用已验证的 R2 目标上下文切换和首包固定内移取消设置。candidate 在源控制器构造阶段略过 AdjacentWindowLaneClearance 的位置装饰层，保留第一目标估计、可达首进路径、抓取、持物定位、四包源选择和其他执行层。所需的目标位置仍来自公开 RGB。

只在公开双盒规划存在、且源 RGB 确认四组互不重叠五块窗口时应用。类方法的临时选择由 try/finally 恢复；执行契约为每个原生进程一个 actor、episodes=1、workers=1。未满足公开条件的分支沿用原构造路径。评测任务名、初始化 seed、评测 quota 和物体真值不参与该分支判断。

- public_dual_geometry.py：选择构造路径并立即恢复方法。
- public_dual_geometry_policy.py：公开规划门控与双角色工厂。
- checks/test_public_dual_geometry.py：生效、旁路和构造异常时的作用域恢复。
- checks/check_public_dual_geometry_factory.py：真实策略加载。
- checks/audit_public_dual_geometry_native.py：全16原生、两个 quota、双角色及旁路对账。

注册与参数位于 experiments/2026-11-27-public-dual-geometry-native16-r1/；当前状态和采用决定见根 current-state.json。每次复现使用新的输出目录，保留原输入与模型清单。

开发16局已闭合：quota10由2/4至3/4，三个成功的完整重放确认每包各五块有效、12次放置倾角均小于0.45度。40新世界×双角色的独立80局仍在执行，尚未采用。
