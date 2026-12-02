# 局部源视觉与搬运限幅对照

本版本在真实闭环中仅部分接入：父类构造时创建的主占位reader仍使用旧R4。证据见checks/local-source-factorial-r1-reader-exposure-r1.json。未完成作业已取消，已完成结果保留，不作为完整替换增益证据。后续修复见../local-source-policy-r2/。

local_source_policy提供parent_fast、parent_slow、local_fast、local_slow四个factory。所有分支沿用源存在/直立门限.90/.85，slow分支仅将TRANSPORT平移步长限制7.5mm。

SourceReaderOverride在reset期间按checkpoint精确匹配原R4占用reader实例，只替换它的read；upright reader的独立checkpoint不匹配，保持原输出。结束或异常时恢复constructor，重复reset有生命周期测试。SlotPresenceReader只读公开RGB和名义CAD，不读取任务标签或物体真值。

开发实验experiments/2026-11-28-local-source-factorial16-r1声明4个已知世界×4分支、完整12000步、单进程单回合。run.sh保存完整导入顺序、141项启动测试、源码/模型SHA与执行环境。结果未闭合前不采用。固定五块抓取仍不能覆盖稀疏1..4块需求。
