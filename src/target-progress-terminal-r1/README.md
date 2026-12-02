# CPU终局监督补充

完整复用target-progress-dataset-r2的100个源世界与80/20回合、8/2全局seed划分。固定动作回放后，使用Mesa llvmpipe生成真实终局三路RGB和同步物理标签，补齐原有稀疏时间截图遗漏的满盒状态。每例检查全部公开EEF/force误差为0，原生终局分数/成功/步数一致，图像内容哈希一致。

采集入口collect_terminal_progress.py，验证规则terminal_progress_receipts.py。准备后源码与来源哈希固定，不修改在途采集。需要先加载execution/analysis-environment.bash及现有冻结run.sh的导入配置，再分别调用--prepare和无--prepare的采集入口。

- plan.json保留原seed分组、100个全部成功/失败源世界与软件渲染环境。
- receipts/保存图像/标签来源、输入输出哈希、物理原生分数和真实占位分解。
- cases/只保存新生成的终局RGB和同步状态/标签；首个已验证pilot以外部引用复用，不复制。
- logs/保留每例执行输出；status.json统计完成与失败，失败不静默跳过或自动重做。
- 初始CPU/GPU渲染差异保留统计；批量生成的重复初始软件JPEG在记录哈希后清理，独立pilot图像保留作视觉核验。

图像与公开机器人/EEF/接触状态可作为模型输入；任务/seed元数据及物理标签仅用于分组和监督。物理占位包括预填充，独立于原生双盒quota。软件图像属于补充渲染域，后续在新seed原生GPU闭环验证；当前没有模型训练或采用结论。

采集为4路CPU，不占GPU。每例新产物限64KiB，总限10MiB；没有复制旧RGB。运行材料在experiments/2026-11-28-target-progress-terminal100-r1。
