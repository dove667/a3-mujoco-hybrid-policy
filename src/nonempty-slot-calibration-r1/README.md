# 非空槽位准入的离线校准

现有槽位门要求占用概率至少.95或至多.05，否则不启用非空规划。已闭合案例显示，未启用时继承空盒流程可能破坏已有饼干。本目录仅检验概率门的校准，未改变actor。

decode只读公开场景预测与由RGB推断的容量；标签、seed和case路径独立用于离线评分和分组。参数在旧组合两轮完整100中拟合，按全局seed留一验证；当前源路由的已观察案例仅为开发验证。

实际训练记录190个单目标世界，开发记录184个。候选门限搜索没有找到训练错准入为零的方案；20个留一seed折仅1折能选出规则，恰在留出的折发生错准入。训练中的反例实际有4块，模型将第五个空槽也预测为占用，概率.98683。另查.98/.99/.995的更严格门，.99及.995排除了该错准入，但正确非空准入覆盖率降为0。没有生成可部署校准模型，没有新增原生评测。

相关检查7项通过。结果保存在experiments/2026-11-29-nonempty-slot-calibration-r1，严格门检查在experiments/2026-11-29-nonempty-slot-strict-check-r1。初始模型数据的数量覆盖不足另见checks/target-scene-original-training-coverage-r1.json，后续应检验平衡数量/布局及保留更多局部图像细节的监督模型。

运行方式：

    CUDA_VISIBLE_DEVICES="" PYTHONPATH=src/nonempty-slot-calibration-r1       python src/nonempty-slot-calibration-r1/run_calibration.py NEW_OUTPUT       --train OLD_CLOSED_COHORT_A OLD_CLOSED_COHORT_B       --development CURRENT_DEVELOPMENT_A CURRENT_DEVELOPMENT_B

入口拒绝覆盖结果，检查场景模型SHA及全局seed隔离。现有反例不允许通过重复选阈值后冒充独立验证。更好的槽位分类仍需完整闭环对照与新seed评测。
