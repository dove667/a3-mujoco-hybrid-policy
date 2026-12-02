# 末批单块源区选择恢复

开发入口为 `final_singleton_source_resume:make_candidate`，以大盒刚性盒沿候选为对照。空大盒的最后一批只有一个格位时，如果原生控制器在一次重观测后仍要求源区观察，SELECT 可消费当帧已经满足原有分辨条件的几何。该格位必须同时受到当前批已接纳的公开 RGB 刷新支持，两个中心相差不超过 3 毫米，手中无物且双指力低于 0.12 N。只消除一次观察锁存，选择、靠近、下探、闭爪和抓取验证均由原控制器执行。

验证用两条封存 SELECT 观测和重建的重试状态调用真实控制器。结果只覆盖进入 APPROACH。参见 `checks/frozen-rim-singleton-resume-controller-r1.json`。
