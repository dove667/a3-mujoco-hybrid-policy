# 公开视觉目标位置精修

末两块倾斜的开发回放中，搬运时基本直立，下降时才倾倒。固定向内3mm可使该例静置240步保持10/10，6mm却使原三块失效。此组件尝试使用已有公开视觉估计确定修正方向与幅度。

## 测量与规则

public_target_refinement.py接收公开target_box候选和自身动作时钟。只处理未确认的临时anchor；候选平移变化不超过6mm、yaw变化不超过.06rad，至少两次不同候选估计间隔3..40次调用、中心一致到1.5mm。重复缓存结果不能充当第二次测量。两估计取平均，与旧anchor做50%融合，平移修正封顶3mm，yaw不改。这里不接收TaskID、seed、配额或仿真对象真值。

target_refinement_scope.py包装单个控制器实例。在已完成预放置观察、从TRANSPORT进入PLACE后，修正下一步使用的缓存放置目标与其公开参考位置；当前返回动作保持不变。每包重置观察，检查anchor版本/中心/yaw仍匹配，单包最多应用一次；close/reset按安装顺序恢复方法。

static_refined_policy.py将组件接入WholePacketDiagnostic的variable分支。其他分支保持原行为。control使用原whole_packet_policy:make_candidate，candidate使用static_refined_policy:make_candidate，模型权重不变。

## 已验证范围

已知小盒的公开测量在motor913/931出现，直到motor932才干预：
- zero：静置最低/最终8；
- 50%融合：偏移[-2.453,.246,0]mm，静置最低/最终10；
- 完全采用：偏移[-4.906,.493,0]mm，静置最低/最终10。

三者介入前EEF/force完全一致，zero全程误差0；两个非零版本只改36条平移命令。结果来自同一世界固定参考路径回放，尚未证明完整策略在新世界中改善。见checks/public-static-target-refinement3-final-r1.json。

10项组件检查通过，包含实际RuleController与variable packet adapter的缓存目标传递；伺服到位由测试fixture指定。真实物理闭环另行验证。工厂导入检查未构造模型或占GPU，回执为checks/static-target-refinement-component-verification-r1.json。

## 原生对照

experiments/2026-11-28-static-target-refinement-native6-r1已冻结6局：已知小盒复现，以及新seed1987053199的小盒/大盒，各control/candidate。全部basic、episodes1/workers1、完整6000/12000预算，4并发，共用原15个模型。已完成原2局和暂停后另行登记的4局完整续跑。续跑位于experiments/2026-11-28-static-refinement-resume4-disk20-r1；中断的部分目录不计样本，原6个声明全部对应到唯一完整报告。

最终目标为覆盖两容量与泛化场景的完整评测稳定达到70%以上通过率。原生结果：control三世界0/3通过、8/40；candidate0/3通过、5/40。已知小盒8→5，新seed小盒和大盒两侧均0且未抬起。根据checks/static-refinement-resumed6-final-r1.json拒绝R1，默认release不变。
