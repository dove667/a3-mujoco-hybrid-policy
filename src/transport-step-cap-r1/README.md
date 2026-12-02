# Transport step cap R1 — retired

首轮适配器遗漏原_servo的第五位置参数tolerance，八个原生声明均技术错误。失败证据见checks/transport-step-cap-r1-errors.json，源码和轨迹保留。使用transport-step-cap-r2，其真实控制器回归复现此问题并验证修复。R1不计有效原生结果，不采用。
