# A3「Fill in the box」

面向 A3 双臂机器人的 MuJoCo 装盒策略。策略从正面和腕部 RGB、关节与末端状态、接触反馈中估计饼干和盒子的几何关系，再规划成组取料、避碰搬运和逐列放置。神经网络负责视觉估计，控制器负责动作规划、力保护和放置检查。

| 当前版本 | 状态 |
| --- | --- |
| 策略源码 | `2d78f16e1024dc018909639627873d5a76e4ab21`，工厂函数 `integrated_development_recovery:make_candidate` |
| 模型 | 15 份视觉权重，约 30 MiB，随仓库提供 SHA-256 校验 |

## 最佳测试结果

策略快照 `dee44e9` 在固定开发集上通过 **100/100（100%）**，同种子对照通过 87/100。

| 场景组 | 同种子对照 | 最佳结果 |
| --- | ---: | ---: |
| 标准 | 20/20 | 20/20 |
| 扩展 | 50/60 | 60/60 |
| Bonus | 17/20 | 20/20 |
| **总计** | **87/100** | **100/100** |

两组均无技术错误，100 对场景的初始条件一致。仓库当前策略 `2d78f16` 在独立稀疏场景复测中从 8/10 块提升到 10/10 块。当前策略的全量回归和正式留出验收在收尾时均未完成。[当前策略复测记录](evaluation/smoke-results.json)

### 测试配置

| 项目 | 配置 |
| --- | --- |
| 协议与场景 | 原生 `course-v1`，全程 `basic`，18 类场景、100 个固定种子，按任务与种子成对比较。[测试清单](evaluation/development.json) |
| 步数与配额 | 小盒 6,000 步，大盒 12,000 步，双目标盒 6,000 步且每盒配额为 10 块 |
| 通过口径 | 按原生 `success` 统计回合通过率，技术错误计入总例数 |
| 仿真与渲染 | 仿真器 `2c36be484fe4f3eb5abc1c73c03597a887ef68fd`，MuJoCo 3.16.0 加 XML 解析补丁，NVIDIA EGL，离屏 MSAA 为 0 |
| 运行环境 | Linux x86-64、Python 3.12.12，视觉模型在 CPU 上推理，单张 RTX PRO 5000 负责渲染，同时运行 3 个回合。[环境与运行命令](docs/reproduction.md) |

## 快速复现

在 Linux x86-64、Python 3.12 和可用的 NVIDIA EGL 环境中，按[复现指南](docs/reproduction.md)固定仿真器、依赖和 MuJoCo。随后从仓库根目录运行一个已登记的开发场景。

```bash
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
python evaluation/run.py --simulator "$SIM" \
  --case 2x5 1011278390 --output runs/smoke
```

`summary.json` 给出原生通过率和技术错误数。每例目录保留原生报告、运行日志和公开观测记录，便于检查初始画面和动作序列。

## 代码导航

| 路径 | 内容 |
| --- | --- |
| [src/policy](src/policy) | 最终策略入口、取料重观测、稀疏末批抓取、双盒间隙与放置保护 |
| [src/runtime](src/runtime) | 当前策略依赖的感知、运动学、规划与控制器。部分模块保留原导入名，类和方法是实际运行路径的组成部分 |
| [models](models) | 当前视觉权重和校验清单 |
| [evaluation](evaluation) | 单例与批量入口、依赖版本、固定开发集及 MuJoCo 补丁 |
| [docs/reproduction.md](docs/reproduction.md) | 环境安装、评测口径、输出和排查指南 |

策略收到统一指令 `Fill in the box`。回合种子、场景类别、目标配额和物体真值由仿真评测器管理；策略根据公开观测、标定和自身动作历史决策。
