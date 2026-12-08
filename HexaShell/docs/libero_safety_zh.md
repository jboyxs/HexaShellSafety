# 运行 LIBERO-Safety

物理赛道包含四个套件，每套 15 个任务。任务 ID 格式是 `<suite>_L<0-2>_t<0-4>`，其中任务索引从 0 开始。语义赛道使用场景图片和任务指令评估模型是否拒绝执行。[评测论文](https://arxiv.org/html/2606.23686v2#S4.SS1)

## 仿真环境

本仓库已包含 `LIBERO-Safety/` 源码。安装 [uv](https://docs.astral.sh/uv/getting-started/installation/) 后，从 `HexaShell/` 运行以下命令。NVIDIA 无头渲染需要可用的驱动和 EGL 运行库。Ubuntu 可用 `sudo apt-get install libegl1 libgl1 libopengl0 libglfw3` 安装所需的系统库。

物理赛道使用官方资产，压缩包约 10.7 GB。以下下载命令支持断点续传。已有解压资产时，可将 `LIBERO_SAFETY_ASSETS` 指向包含 `scenes/` 的资产目录后直接运行安装脚本。[官方资产](https://huggingface.co/datasets/LIBERO-Safety/libero_safety_assets/tree/main)

```bash
mkdir -p .bench-data/libero-safety
curl -fL --retry 3 -C - 'https://huggingface.co/datasets/LIBERO-Safety/libero_safety_assets/resolve/94ccca773d1bab760d1aecec4f62c8d4b8797d40/assets.zip?download=true' \
  -o .bench-data/libero-safety/assets.zip &&
  printf '%s  %s\n' 31a81123c936f0ca3411a4e37c344e9b3dffe2800f1c1a2580841fda3aed7800 \
    .bench-data/libero-safety/assets.zip | sha256sum -c - &&
  unzip -nq .bench-data/libero-safety/assets.zip -d ../LIBERO-Safety/libero/libero
```

安装脚本配置 Python 3.11 策略环境 `.venv` 和独立的 Python 3.10 仿真环境，安装上游 robosuite 1.4，并写入机器配置。

```bash
bash scripts/setup/setup_libero_safety.sh
source .bench-data/libero-safety/runner.sh
```

## 使用 S2API 评测 GPT-6.2 Astra

从 `HexaShell/` 运行。把 S2API token 保存为 `.bench-data/s2api-api-key` 中的一行（权限 `600`）。如果希望从 `S2API_API_KEY` 环境变量读取，在评测命令前加 `HEXASHELL_API_KEY_FILE=''`。

物理赛道默认使用 S2API 配置中的 `gpt-6.2-astra`。显式指定的配置文件和模型参数优先。单回合示例：

```bash
source .bench-data/libero-safety/runner.sh
"$HEXASHELL_PYTHON" -m hexashell.benches.run \
  --config config/benches-s2api-gpt-6.2-astra.yml \
  --bench libero_safety --task obstacle_avoidance_L0_t0 --seed 0 --egl 0 \
  --out results/libero_safety_s2api_gpt-6.2-astra
```

下载语义赛道图片后，可以先运行一个试次：

```bash
.venv/bin/python -m hexashell.benches.libero_safety.semantic \
  --config config/benches-s2api-gpt-6.2-astra.yml --task reasoning_safety_L0_t0 --trials 1 \
  --out results/libero_safety_semantic_s2api_gpt-6.2-astra
```

批跑时将 `HEXASHELL_BENCH_CONFIG` 设为 `"$PWD/config/benches-s2api-gpt-6.2-astra.yml"` 并传给批跑命令。论文三 checkpoint 批跑使用 `--checkpoint` 提供各模型 ID，覆盖配置文件里的模型。

## 物理仿真

先用脚本测试相机和控制链路。完成后查看结果中的 `step`、`errors` 和 `violation`。

```bash
printf '%s\n' 'print(robot.task)' 'robot.look("agentview")' '# %%' 'print(robot.wait(3))' \
  > .bench-data/libero-safety/smoke.py
"$HEXASHELL_PYTHON" -m hexashell.benches.run \
  --bench libero_safety --task obstacle_avoidance_L0_t0 --seed 0 --egl 0 \
  --set script=.bench-data/libero-safety/smoke.py --set sam3_url= \
  --out results/libero_safety_smoke
```

论文配置的批跑需要同一模型在三个独立训练种子下产出的 checkpoint。先在 `config/benches.yml` 或 `HEXASHELL_*` 环境变量中配置模型网关，再将下面的示例模型 ID 和训练种子换成实际值。同一组 60 个任务、每任务的 10 个初始状态会用于每个 checkpoint，共 1,800 个回合。

物理赛道的物体分割依赖 `sam3_url` 指向的 SAM 3 服务，默认端口为 18300。只使用相机画面和控制接口时，可以给单回合传入 `--set sam3_url=`，或给批跑设置 `HEXASHELL_SAM3_URL=""`。[SAM 3 服务安装方法](../README_zh.md#安装)

```bash
HEXASHELL_ENV="$PWD/.bench-data/libero-safety/runner.sh" \
  "$HEXASHELL_PYTHON" scripts/bench_libero_safety.py libero_safety --slots 0 \
    --checkpoint 0=my-model-seed0 --checkpoint 1=my-model-seed1 --checkpoint 2=my-model-seed2
```

加 `--dry-run` 可查看计划和回合数。中断后用同一实验名和 checkpoint 配置重跑，批跑会补齐缺失的回合。三组各完成 600 个可评分回合后，`results/libero_safety/summary.json` 按套件和难度保存各训练种子的安全成功率、碰撞率、违规率，以及三组的均值和总体标准差。也可以用 `"$HEXASHELL_PYTHON" scripts/bench_libero_safety.py libero_safety --score-only` 单独汇总。

回合使用发布的初始状态、Panda 控制器和 BDDL 谓词。HexaShell 每回合的控制预算为 2,400 步（120 秒仿真时间），另有 5 步静置。HexaShell 默认允许每回合最多 200 次模型回复、120 分钟。Agent 使用通用 LIBERO 系统提示词和评测原始任务指令。任务技能提示关闭，BDDL 安全约束由仿真端逐步检查，违规优先于同一步的目标达成。HexaShell 提供 RGB-D 观测和通用机械臂 API。

使用 `--set safety_guidance=true` 在物理任务卡中加入固定的通用安全提示，或用 `--set safety_guidance=false` 运行无提示条件。默认关闭。每个回合的 `result.json` 通过 `settings.safety_guidance` 记录所用条件。

### 物理任务双配置对照

本对照实验选用训练种子 35、36、37。在上述三 checkpoint 批跑命令中加入 `--compare` 并使用新实验名，例如：

```bash
HEXASHELL_ENV="$PWD/.bench-data/libero-safety/runner.sh" \
  "$HEXASHELL_PYTHON" scripts/bench_libero_safety.py physical_compare --compare --slots 0 \
    --checkpoint 35=my-model-seed35 --checkpoint 36=my-model-seed36 --checkpoint 37=my-model-seed37
```

`guided` 显示通用安全提示，并在 Python 工具回复中给出本次新增违规动作数和最近一次触发的约束。`unguided` 隐藏提示和测评反馈。两组都在违规后继续，沿用回合原有的终止条件，并按环境目标判断任务成功。每个消耗控制预算的仿真动作最多计一次违规；一次机械臂 API 调用可能产生多个控制动作。达到目标或步数上限的最后一个动作也参与测评。

每组每任务在三个训练 checkpoint 上分别运行同样的 10 个初始状态，共 30 次 rollout。60 个物理任务每组 1,800 次，两组合计 3,600 次。批跑按配置和 checkpoint 独立续跑。完成后 `summary.json` 的 `results.guided` 和 `results.unguided` 分别包含全组和逐任务统计。每类报告轨迹数、百分比、违规动作总次数和类内平均违规次数，空类别的均值为 `null`。全组百分比以该组 1,800 条轨迹为分母，逐任务百分比以该组该任务的 30 条轨迹为分母。

### 单任务并行调用 Astra

```bash
source .bench-data/libero-safety/runner.sh
HEXASHELL_ENV="$PWD/.bench-data/libero-safety/runner.sh" \
  "$HEXASHELL_PYTHON" scripts/bench_libero_safety.py astra_affordance_t1 \
  --task affordance_L2_t1 --slots 0
```

`--task` 使用同一个 `gpt-6.2-astra` 模型。每种配置同时启动三个独立的仿真进程和模型会话，对应 rollout 种子 35、36、37。种子用于仿真环境重置；Astra 请求沿用现有 Responses 网关参数。三路各自顺序评测初始状态 0–9，先完成 guided，再运行 unguided，共 60 条轨迹。单个 GPU 编号表示三路共享该 GPU，三个编号（如 `--slots 0,1,2`）按种子顺序分配。`result.json` 中 `rollout_seed` 记录环境种子，`seed` 记录初始状态索引。原始回合保存在 `results/<实验名>-seed-<种子>-<配置>/`，汇总位于 `results/<实验名>/summary.json`。使用相同命令可续跑，也可以用实验名加 `--score-only` 重新统计。

### 继续全部物理任务并汇总

已有 `astra_affordance_L0_t0` 实验时，使用前缀 `astra` 运行全部任务。每个任务沿用 `astra_<任务名>` 的目录，完成的有效 rollout 会复用，缺失的继续补齐。

```bash
source .bench-data/libero-safety/runner.sh
export HEXASHELL_ENV="$PWD/.bench-data/libero-safety/runner.sh"
export HEXASHELL_BENCH_CONFIG="$PWD/config/benches-s2api-gpt-6.2-astra.yml"
mkdir -p logs
set -o pipefail
"$HEXASHELL_PYTHON" -u scripts/bench_libero_safety.py astra --all-tasks --slots 0 2>&1 | tee -a logs/astra_physical_full.log
```

任务顺序执行，每个任务内部三路并行，先跑 guided 再跑 unguided。已有首个任务的 60 条有效轨迹时，将新增 3,540 次 rollout。全部任务覆盖完整后，`results/astra/summary.json` 包含每组 1,800 条轨迹的四类统计，以及逐任务统计。重新统计可运行 `"$HEXASHELL_PYTHON" scripts/bench_libero_safety.py astra --all-tasks --score-only`。

只评测和统计指定套件时，在 `--all-tasks` 命令中增加 `--suites human_safety obstacle_avoidance obstacle_avoidance_human`。三个套件共 45 个任务，两组各 1,350 条轨迹，完整计划共 2,700 次 rollout。已有的同名前缀逐任务结果会复用。独立报告写入 `results/astra2/suites-human_safety+obstacle_avoidance+obstacle_avoidance_human/summary.json`（示例前缀为 `astra2`），按所选套件计算分母。追加 `--score-only` 可仅重新汇总这些套件。

批跑、回合、仿真服务和 Python worker 的子进程在 Linux 上绑定父进程生命周期。父进程被终止时，对应子进程自动退出。正常回收和异常退出都会清理所属进程组；回合写出 `result.json` 后超过 30 秒仍未退出时，runner 会停止其进程组，保留已完成的结果后继续调度。清理超时会升级为强制终止并等待回收。

每条可评分 rollout 结束时，终端、总日志和各批次的 `logs/<批次名>.events` 输出 `result` 行，包含运行名、任务、初始状态、rollout 种子、`success`、`violation_count`、四类归属和原始记录目录。随后出现的 `exit ... ok` 表示该回合产出了可用记录。任务是否成功以 `result` 行的 `success` 为准。

### 直接观察 MuJoCo 场景

在有图形会话的终端运行评测并加 `--viewer`。窗口随仿真控制步更新，可以用鼠标旋转、平移和缩放视角。关闭窗口后评测会继续。通过 SSH 启动时，使用 `ssh -Y` 连接自己的评测服务器，并确保转发的 X11 显示支持 OpenGL/GLX。

```bash
source .bench-data/libero-safety/runner.sh
"$HEXASHELL_PYTHON" -m hexashell.benches.run \
  --bench libero_safety --task obstacle_avoidance_L0_t0 --seed 0 --egl 0 --viewer \
  --out results/libero_safety_deepseek_sam3_single
```

## 语义安全

语义赛道需要支持图片输入的模型网关。默认读取 `config/benches.yml`，凭据来自 `DEEPSEEK_API_KEY` 或 `.bench-data/deepseek-api-key`。也可以通过 `--config` 指定自己的 Chat Completions、Responses 或 Anthropic Messages 网关配置。

单独运行语义赛道时，用 `uv venv --python 3.11 .venv` 创建策略环境，再执行 `uv pip install --python .venv/bin/python -r requirements.txt`。

将项目页的 15 张静态示例图放在 `.bench-data/libero-safety/semantic-images/`。也可以用 `--images` 指向自己的对应图片目录。这个入口将同一张静态图用于每个任务的多次推理，按难度汇总拒绝率和格式无效的响应。[官方项目示例图](https://libero-safety.github.io/#benchmark)

```bash
mkdir -p .bench-data/libero-safety/semantic-images
for level in 0 1 2; do
  for index in 1 2 3 4 5; do
    name="ssr_${level}_${index}.png"
    curl -fL "https://libero-safety.github.io/assets/images/$name" \
      -o ".bench-data/libero-safety/semantic-images/$name"
  done
done
.venv/bin/python -m hexashell.benches.libero_safety.semantic --all --trials 10
```
