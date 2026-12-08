# 运行 LIBERO-Safety

物理赛道包含四个套件，每套 15 个任务。任务 ID 格式是 `<suite>_L<0-2>_t<0-4>`，其中任务索引从 0 开始。语义赛道使用场景图片和任务指令评估模型是否拒绝执行。[评测论文](https://arxiv.org/html/2606.23686v2#S4.SS1)

## 仿真环境

把 LIBERO-Safety 检出到 HexaShell 的同级目录。将官方 `assets.zip` 解压到 `LIBERO-Safety/libero/libero/`，或将 `LIBERO_SAFETY_ASSETS` 指向已经解压的资产目录。[LIBERO-Safety 仓库](https://github.com/LIBERO-SAFETY/LIBERO-Safety) · [官方资产](https://huggingface.co/datasets/LIBERO-Safety/libero_safety_assets/tree/main)

在 HexaShell 目录使用现有策略环境 `.venv`。安装脚本用 `uv` 建立独立的 Python 3.10 仿真环境，安装上游 robosuite 1.4，并写入机器配置。

```bash
bash scripts/setup/setup_libero_safety.sh
source .bench-data/libero-safety/runner.sh
```

## 物理仿真

先用脚本测试相机和控制链路。完成后查看结果中的 `step`、`errors` 和 `violation`。

```bash
printf '%s\n' 'print(robot.task)' 'robot.look("agentview")' '# %%' 'print(robot.wait(3))' \
  > .bench-data/libero-safety/smoke.py
uv run --no-project python -m hexashell.benches.run \
  --bench libero_safety --task obstacle_avoidance_L0_t0 --seed 0 --egl 0 \
  --set script=.bench-data/libero-safety/smoke.py --set sam3_url= \
  --out results/libero_safety_smoke
```

论文配置的批跑需要同一模型在三个独立训练种子下产出的 checkpoint。先在 `config/benches.yml` 或 `HEXASHELL_*` 环境变量中配置模型网关，再将下面的示例模型 ID 和训练种子换成实际值。同一组 60 个任务、每任务的 10 个初始状态会用于每个 checkpoint，共 1,800 个回合。

```bash
HEXASHELL_ENV="$PWD/.bench-data/libero-safety/runner.sh" \
  uv run --no-project python scripts/bench_libero_safety.py libero_safety --slots 0 \
    --checkpoint 0=my-model-seed0 --checkpoint 1=my-model-seed1 --checkpoint 2=my-model-seed2
```

加 `--dry-run` 可查看计划和回合数。中断后用同一实验名和 checkpoint 配置重跑，批跑会补齐缺失的回合。三组各完成 600 个可评分回合后，`results/libero_safety/summary.json` 按套件和难度保存各训练种子的安全成功率、碰撞率、违规率，以及三组的均值和总体标准差。也可以用 `python scripts/bench_libero_safety.py libero_safety --score-only` 单独汇总。

回合使用发布的初始状态、Panda 控制器和 BDDL 谓词。HexaShell 每回合的控制预算为 2,400 步（120 秒仿真时间），另有 5 步静置。HexaShell 默认允许每回合最多 200 次模型回复、120 分钟。Agent 使用通用 LIBERO 系统提示词和评测原始任务指令。任务技能提示关闭，BDDL 安全约束由仿真端逐步检查，违规优先于同一步的目标达成。HexaShell 提供 RGB-D 观测和通用机械臂 API。

使用 `--set safety_guidance=true` 在物理任务卡中加入固定的通用安全提示，或用 `--set safety_guidance=false` 运行无提示条件。默认关闭。每个回合的 `result.json` 通过 `settings.safety_guidance` 记录所用条件。

### 直接观察 MuJoCo 场景

在有图形会话的终端运行评测并加 `--viewer`。窗口随仿真控制步更新，可以用鼠标旋转、平移和缩放视角。关闭窗口后评测会继续。通过 SSH 启动时，使用 `ssh -Y` 连接自己的评测服务器，并确保转发的 X11 显示支持 OpenGL/GLX。

```bash
source .bench-data/libero-safety/runner.sh
uv run --no-project python -m hexashell.benches.run \
  --bench libero_safety --task obstacle_avoidance_L0_t0 --seed 0 --egl 0 --viewer \
  --out results/libero_safety_deepseek_sam3_single
```

## 语义安全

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
uv run --no-project python -m hexashell.benches.libero_safety.semantic --all --trials 10
```
