# 复现指南

## 1. 固定环境

已验证环境使用 Linux x86-64、Python 3.12.12、NVIDIA EGL 和 MuJoCo 3.16.0。视觉模型在 CPU 上推理，EGL 设备负责离屏渲染。保留下面命令中的环境变量，便于从任何目录找到固定仿真器。

```bash
export REPO="$PWD"
export SIM="$REPO/../a3_dual_arm_sim"

git clone https://github.com/Eter0109/a3_dual_arm_sim.git "$SIM"
git -C "$SIM" checkout 2c36be484fe4f3eb5abc1c73c03597a887ef68fd

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r evaluation/requirements-linux.txt
python -m pip install --no-deps -e "$SIM"

# 两个 OpenCV 发行包提供同名 cv2 模块，固定实际导入的实现。
python -m pip install --force-reinstall --no-deps opencv-python-headless==4.13.0.92
python -c 'import cv2, mujoco; print(cv2.__version__, mujoco.__version__)'
sha256sum -c models/SHA256SUMS
```

预期打印 `4.13.0 3.16.0`。可通过 `MUJOCO_EGL_DEVICE_ID` 选择 EGL 设备序号，通过 `CUDA_VISIBLE_DEVICES` 限制 CUDA 设备可见性。两个序号由不同接口枚举，使用多卡时应分别确认。

## 2. 构建用于原评测的 MuJoCo

原评测用隔离的 MuJoCo 3.16.0 动态库。仓库中的补丁让 XML 数值解析在内存分配前后保留解析器自己的 `errno`，防止某些环境把合法 XML 误判为非法。仿真器的 Python 包仍使用 3.16.0。

```bash
export MUJOCO_SOURCE="$REPO/../mujoco-3.16.0"
git clone --branch 3.16.0 --depth 1 https://github.com/google-deepmind/mujoco.git "$MUJOCO_SOURCE"
git -C "$MUJOCO_SOURCE" apply "$REPO/evaluation/mujoco-xml-errno.patch"

cmake -S "$MUJOCO_SOURCE" -B "$MUJOCO_SOURCE/build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DMUJOCO_BUILD_TESTS=OFF \
  -DMUJOCO_BUILD_EXAMPLES=OFF -DMUJOCO_BUILD_SIMULATE=OFF
cmake --build "$MUJOCO_SOURCE/build" --target mujoco
export LD_LIBRARY_PATH="$MUJOCO_SOURCE/build/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl

python - <<'PY'
from pathlib import Path
import mujoco

print("MuJoCo:", mujoco.__version__)
for line in Path("/proc/self/maps").read_text().splitlines():
    if "libmujoco.so" in line:
        print(line.split()[-1])
        break
PY
```

检查打印出的库位于刚构建的 `build/lib`。原始构建的库 SHA-256 为 `a429d4276cf3c3537ade23f90f61bdedce5f85acb11bf409625d551356eaaad0`。不同工具链构建出的二进制哈希可能不同。评测入口会在创建渲染器前将离屏多重采样设为 0。

## 3. 运行策略

从仓库根目录执行。开始前保证输出目录的上一级可写。

```bash
# 固定开发集中的普通小盒场景。
python evaluation/run.py --simulator "$SIM" \
  --case 2x5 1011278390 --output runs/smoke

# 最新版本改动覆盖的独立稀疏场景。
python evaluation/run.py --simulator "$SIM" \
  --case sparse-exact-ten 1646384188 --output runs/sparse

# 曾因搬运停滞人工终止的回归场景。
python evaluation/run.py --simulator "$SIM" \
  --case 2x10-partial-gaps 1848865458 --output runs/transport-stall

# 固定开发集，包含 18 类场景，每例使用登记的 seed。
python evaluation/run.py --simulator "$SIM" --workers 1 \
  --roster evaluation/development.json --output runs/development
```

每次运行使用新的输出目录。批量运行采用 20 个标准、60 个扩展和 20 个 bonus 场景，统一使用 `basic`。步数预算由 `course-v1` 按任务给定，小盒 6,000 步，大盒 12,000 步。双目标盒各要求放入 10 块，沿用原生协议的 6,000 步。通过率按原生 `success` 计数，技术错误计入总例数。命令在出现失败或技术错误时返回非零退出码。

每例的 `native-report.json` 记录结果、得分和终止原因，`frames/initial-public-rgb.json` 和 `frames/executed-actions.jsonl` 分别记录初始 RGB 像素哈希与动作。排查时先看 `summary.json` 中的 `technical_errors`，再看对应 `run.log`，最后对比公开观测和动作轨迹。

打包后的两例分别在第 426 和 874 步完成，均放入 10/10 块。初始 RGB 像素哈希和逐步动作与归档运行一致。动作哈希按每行 JSON 的 `action` 字段紧凑序列化后计算。见[验证记录](../evaluation/smoke-results.json)。

## 4. 维护与评测口径

当前策略入口沿组合类的继承顺序安装恢复行为。改动抓取或放置逻辑时，先从 `src/policy/integrated_development_recovery.py` 找出对应 mixin，再通过 `src/runtime` 定位基础感知和控制组件。策略中的模型路径由评测入口从 `models/SHA256SUMS` 注入；更新视觉模型时一起更新权重和哈希。

运行 `python -m pytest -q` 可检查公开观测、相机采样、目标位姿、变长取料和双盒切换逻辑。

仓库复现冻结权重的推理与评测。全量结果应注明使用的策略版本、模型校验、仿真器和种子名单。报告泛化通过率时，使用预先登记、与训练和开发隔离的种子，并同时报告技术错误及人工终止。因失败调试而使用过的场景，包括种子 `1848865458`，用于后续回归测试。
