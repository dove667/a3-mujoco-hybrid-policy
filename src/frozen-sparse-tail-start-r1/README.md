# 大盒稀疏库存的尾格先取

开发工厂为 `frozen_sparse_tail_start_policy:make_candidate`，配对参考为 `frozen_integrated_fill_policy_r3:make_candidate`。普通指令通过第三版整合策略解析。初始空大盒的可变包计划确认 20 个源槽位恰好覆盖全部预留后，才检查首包的外侧槽位是否为空，以及末格是否有显著高于内侧低置信槽位的直立支持。两个模型须对齐到同一公开源格坐标。

触发时先单取末格，再按原计划处理首包剩余部分。源槽位与目标槽位的对应保持一致。使用相同的原生视觉对齐、接触、抓取验证和释放检查。启动与重置见 `checks/frozen-sparse-tail-startup-r1.json`。闭环验证需覆盖末格抓取和随后放置的相邻间隙。
