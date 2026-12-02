# 非空目标盒的均衡初始观测

本组件补齐目标盒已有1–9块饼干时的监督数据。每种数量使用64个训练、16个验证、16个测试世界，共864例。不同分区的seed互斥，并排除已有实验登记的seed。唯一指令为Fill in the box，场景为固定上游course-v1的variable-prefill/basic。

## 输入与标签

每例保存公开front、left_wrist、right_wrist三路256×256无损RGB，以及机器人state、EEF和force。reset_metadata中的初始数量与prefilled_slot_ids只用于离线监督和标签验收。种子分层函数仅供采集器使用，actor不得导入；实际reset若因上游重试改变数量，记为reset_error并拒绝训练准入。

当前只覆盖上游的按列前缀摆放布局。任意空槽分布、运动中的遮挡和其他容量需要另外验证。该数据集用于改进视觉监督，未产生新的闭环评测成绩。

## 文件职责

- balanced_prefill_plan.py：按官方首次reset的随机过程分层选seed，验证数量和分区。
- collect_balanced_resets.py：一批使用四个spawn worker，每个worker复用环境；保存逐例回执和增量汇总。
- execution/prepare_balanced_prefill_data.py：先登记三例训练域试采样，再从冻结提案登记正式864例。
- checks/audit_balanced_prefill_dataset.py：验证终态、源码SHA、逐例标签、三路图像、分区输入去重、显卡释放和磁盘预算。

数据盘下限20GiB；数据集预算1GiB。正式采集申请一张卡、2048MiB和四个worker。已有GPU独占租约未结束时等待，不附加未登记子进程。

## 当前验收

三例CPU/Mesa试采样位于experiments/2026-11-29-balanced-prefill-pilot3-r1；数量1/4/9均完成，9张图核验通过，9项计划检查通过。三例均来自训练分区，后续正式采集中复用这三个世界的关系已登记。验证和测试世界未用于试采样。checks/balanced-prefill-pilot3-final-r1.json记录约0.81MiB的实际目录大小；这三例不单独作为正式训练数据集准入。

正式计划位于experiments/2026-11-29-balanced-prefill-reset864-r1，分区576/144/144；已在GPU5采集完成并释放租约，864/864、2592张图、零重置错误；checks/balanced-prefill-reset864-final-r1.json完整验收通过，实际172247535字节。

## 复现

在研究仓库设置PY、HARNESS_ROOT及RESOURCE_ROOT后，按以下顺序创建新目录；所有产物保存在服务器：

    export PYTHONPATH="$PWD/src/balanced-prefill-data-r1:$PWD/execution:$PWD/checks"
    "$PY" execution/prepare_balanced_prefill_data.py "$PILOT"
    bash "$PILOT/run.sh"
    "$PY" checks/audit_balanced_prefill_dataset.py "$PILOT" "$PILOT_AUDIT"
    "$PY" execution/prepare_balanced_prefill_data.py "$DATASET" --from-pilot "$PILOT"
    PYTHONPATH="$HARNESS_ROOT/src" "$PY" execution/run_with_shared_gpu_lease_parallel.py "$RESOURCE_ROOT" "$DATASET" --device "$GPU" --memory-mb 2048 --max-concurrent-episodes 4
    "$PY" checks/audit_balanced_prefill_dataset.py "$DATASET" "$DATASET_AUDIT"

正式数据只有全部864例完成、标签一致、源码末校验和租约释放均通过后才准入。已有目录拒绝覆盖；中断数据保留原始回执，另建版本处理。

## 第一轮监督对照

正式864例审计通过后，prepare_balanced_scene_trial.py将旧1152例和新864例合成2016条图像引用，拒绝跨数据集重复seed以及同一seed跨分区，不复制图像。旧训练936例与新训练576例合成1512例；验证、测试各252例，其中各144例来自新数据。旧测试仅用于回归，新测试在学习率和checkpoint选定后首次比较。

模型沿用原front+left_wrist全图scene head，严格载入R2权重；控制器、架构、损失和按task逆频率采样均保持已有实现。两个学习率.0001/.0003，各2000步，batch32，CPU四线程。该轮先隔离新增均衡数据的效果，ROI结构实验留待实际结果决定。候选按现有validation综合分数选择；测试不参与选择。每个学习率仅覆盖保存最佳checkpoint，不存优化器历史。

    export PYTHONPATH="$PWD/src/balanced-prefill-data-r1:$PWD/execution:$PWD/checks"
    "$PY" execution/prepare_balanced_scene_trial.py "$DATASET" "$TRIAL"
    bash "$TRIAL/run.sh"
    export PYTHONPATH="$PWD/src/target-scene-supervision-r1:$PWD/checks"
    CUDA_VISIBLE_DEVICES="" "$PY" checks/measure_balanced_scene_masks.py "$TRIAL" "$MASK_REPORT"

mask报告分别比较新旧数据的每数量整组槽位准确数、.05/.95整组高置信错误数、instance/capacity头与mask联合正确数。固定阈值统计只考察mask置信，不冒充actor实际接管率；即使离线改善，也要后续同卡原生配对核对原有内容保留、实际抓取和撤手稳定性。准备器、统计器已通过六项针对性检查，以及实际三例pilot拒绝检查；正式训练现已闭合，见下方结果。

## 第一轮结果

experiments/2026-11-29-balanced-scene-supervision-r1已完成两个学习率，各2000步。validation选择.0003的step1400；初始化仍为原R2，候选SHA为b5181ccdb4e9ea01954a6ecb913e6f74abb95b2f3d242fcff4829cc979ecf78b。仅保存两份best权重，共4924074字节。

新144例测试：整组slot mask正确40→53；固定.05/.95整组高置信错误11→1，但高置信正确5→3。旧108例测试的mask均为103正确，原生回合未增加。新域平均计数绝对误差.9444→.7569；新域粗定位均值4.378→4.673mm。效果尚不足接管非空规划，不采用新权重。检查原文checks/balanced-scene-masks-final-r1.json；训练曲线与每次validation保存在实验model目录。

新test首次比较发生在学习率与checkpoint选定后。它现在已被观察，后续同集比较标为保留开发结果；最终采用需要新原生分布和独立复测。下一假设是公开目标局部图像和逐槽监督，不直接继续堆相同全图训练。
