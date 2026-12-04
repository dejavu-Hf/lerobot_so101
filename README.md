# 🤖 LeRobot Tutorial with MuJoCo

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-orange.svg" alt="License: Apache 2.0"></a>
  <a href="https://github.com/jeongeun980906/lerobot-mujoco-tutorial"><img src="https://img.shields.io/badge/Based%20on-jeongeun980906%2Flerobot--mujoco--tutorial-gree.svg" alt="Based on jeongeun980906/lerobot-mujoco-tutorial"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-green.svg" alt="Python 3.10+"></a>
  <a href="https://mujoco.readthedocs.io/"><img src="https://img.shields.io/badge/MuJoCo-3.1.6-red.svg" alt="MuJoCo 3.1.6"></a>
</p>

🦾 这是一个基于 LeRobot 和 MuJoCo 的抓取放置任务复现仓库，包含数据采集、数据回放、ACT 训练与部署，以及 pi_0 和 SmolVLA 的训练/推理示例。

> “基于开源项目 ***https://github.com/jeongeun980906/lerobot-mujoco-tutorial*** 的复现”

## 本机项目入口 / Local project entry points

当前项目主要用于 MuJoCo 仿真。SO-101 的键盘练习与预训练 ACT 试抓都已在本机运行。原仓库的采集、训练和部署教程使用 OMY 仿真场景，SO-101 真机侧目前可以离线回放观测。

The project currently centers on MuJoCo simulation. SO-101 keyboard practice and pretrained ACT trials have run locally. The original collection, training, and deployment tutorial uses the simulated OMY arm. The SO-101 hardware-side entry point currently supports offline observation replay.

| 用途 / Workflow | 入口 / Entry point | 当前状态 / Status |
| --- | --- | --- |
| SO-101 Windows 图形工作台 / Desktop workflow | [Start_SO101_Workflow.vbs](Start_SO101_Workflow.vbs) | 用按钮进行设备标定、演示采集、ACT 训练和真机推理。界面与训练存权重已验证，硬件流程待连接设备测试。 / Provides buttons for calibration, recording, ACT training, and live inference. The UI and training checkpoint were verified locally. [操作说明 / Guide](docs/SO101_图形工作台.md) |
| SO-101 独立运行脚本 / Standalone scripts | [lerobot/so101_scripts](lerobot/so101_scripts/README.md) | 采集、ACT 与 SmolVLA 训练及真机推理。每步提供 Python 脚本和 Windows 双击入口。 / Recording, ACT and SmolVLA training, and live inference, with Python scripts and Windows launchers. |
| SO-101 键盘仿真 / Keyboard simulation | [Start_SO101.cmd](Start_SO101.cmd) | 本机可运行。使用本机的 `yolov8` Python 环境和学习仓库中的 `teleop_preview.py`。 / Runs locally using the existing `yolov8` environment and the learning workspace's preview script. |
| SO-101 ACT 仿真 / ACT simulation | [Start_SO101_ACT.cmd](Start_SO101_ACT.cmd) → [run_sim.py](act_demo/odsc/simulation/run_sim.py) | 本机已验证胶带入托。双击后可拖动目标、按回车试抓，结束后机械臂回位。使用 `.env-act`。 / Tape placement verified locally. Drag a target and press Enter. The arm returns home after each trial. Uses `.env-act`. |
| OMY 仿真采集与训练 / OMY simulation collection and training | [采集 / collect](tutorials/omy/1.collect_data.ipynb) → [回放 / replay](tutorials/omy/2.visualize_data.ipynb) → [训练 / train](tutorials/omy/3.train.ipynb) → [部署 / deploy](tutorials/omy/4.deploy.ipynb) | 原仓库教程，完整的 Windows 流程待实机环境验收。 / Original tutorial. Full Windows workflow awaits local validation. |
| SO-101 离线推理 / Offline inference | [run_real.py](act_demo/odsc/hardware/run_real.py) | 读已录制的关节位置与两路 RGB 图像，打印 ACT 动作。 / Reads recorded joint positions and two RGB images, then prints ACT actions. |
| SO-101 真机接入 / Live hardware | [真机脚本 / Hardware scripts](lerobot/so101_scripts/README.md) | ACT 与 SmolVLA 可通过 LeRobot 真机入口启动，实际录制及电机执行待连接设备验收。 / LeRobot entry points are available for ACT and SmolVLA. Recording and motor execution await hardware validation. |

仿真与离线入口共用 [act_policy.py](act_demo/odsc/shared/act_policy.py) 加载权重和计算动作。当前 ODSC 权重与仿真相机、关节角度约定和抓取场景配套。真机接入时，需要核对相机视角及标定、关节零点与方向、动作单位和限位。命令和输入格式见 [SO-101 ACT 双语使用说明](docs/SO101_ACT_使用说明.md)。

Simulation and offline replay share [act_policy.py](act_demo/odsc/shared/act_policy.py). The ODSC checkpoint matches its simulated cameras, joint-angle convention, and task scene. Live hardware integration requires checking camera viewpoints and calibration, joint zeros and directions, action units, and travel limits. See the [bilingual SO-101 ACT guide](docs/SO101_ACT_使用说明.md) for commands and input format.

## 📦 项目内容

- 机械臂 teleoperation 采集示范数据
- 回放与可视化采集到的数据
- ACT 训练与仿真部署
- 语言条件环境的数据采集与可视化
- pi_0 和 SmolVLA 的训练与部署配置

## 🗂 仓库结构

```text
Lerobot-Mujoco/
├── Start_SO101_Workflow.vbs  Windows 工作台 / Desktop workbench
├── Start_SO101*.cmd      SO-101 仿真入口 / Simulation launchers
├── act_demo/odsc/        SO-101 预训练 ACT / Pretrained SO-101 ACT
│   ├── simulation/      MuJoCo 执行与窗口 / Simulation and viewer
│   ├── hardware/        工作台与离线回放 / Workbench and offline replay
│   ├── shared/          权重加载和推理 / Model loading and inference
│   ├── checkpoint/      ODSC 权重与归一化文件 / Checkpoint and normalization
│   ├── scene/           ODSC 场景和资产 / Matching scene and assets
│   └── vendor/          固定版本的 LeRobot 源码 / Pinned LeRobot source
├── docs/                操作说明与旧文档 / Guides and archived docs
├── mujoco_env/          教程和键盘练习的仿真环境 / Tutorial and keyboard simulation
├── asset/               教程场景与模型 / Tutorial scenes and models
├── lerobot/             随附源码和 so101_scripts/ / Bundled source and SO-101 scripts
├── so101_runs/          采集数据、训练权重和评估 / Recordings, checkpoints and evaluations
├── tutorials/omy/      OMY Notebook 和 configs/ / OMY notebooks and configs
└── archive/             调试导出和安装日志 / Diagnostic exports and install logs
```

在 Jupyter 中打开 `tutorials/omy/` 下的 Notebook，先运行第一个「项目路径」代码单元格。旧 Notebook 的场景、数据及权重相对路径指向项目根目录。 / Open a notebook under `tutorials/omy/` and run its first setup cell. The notebooks resolve their existing scene, data, and checkpoint paths from the project root.

- [1.collect_data.ipynb](tutorials/omy/1.collect_data.ipynb): 数据采集
- [2.visualize_data.ipynb](tutorials/omy/2.visualize_data.ipynb): 数据回放与可视化
- [3.train.ipynb](tutorials/omy/3.train.ipynb): ACT 训练
- [4.deploy.ipynb](tutorials/omy/4.deploy.ipynb): ACT 部署
- [5.language_env.ipynb](tutorials/omy/5.language_env.ipynb): 语言条件环境采集
- [6.visualize_data.ipynb](tutorials/omy/6.visualize_data.ipynb): 语言条件数据可视化
- [7.pi0.ipynb](tutorials/omy/7.pi0.ipynb): pi_0 部署
- [8.smolvla.ipynb](tutorials/omy/8.smolvla.ipynb): SmolVLA 部署
- [train_model.py](train_model.py): 统一训练入口
- [pi0_omy.yaml](tutorials/omy/configs/pi0_omy.yaml): pi_0 训练配置
- [smolvla_omy.yaml](tutorials/omy/configs/smolvla_omy.yaml): SmolVLA 训练配置

## 🛠 安装

本节适用于原仓库 OMY 教程。本机 SO-101 ACT 的独立环境与启动方式见上方入口表。

测试环境：Python 3.10，MuJoCo 3.1.6。

建议直接安装依赖，不要用 `pip install lerobot` 单独安装官方包，否则容易和当前仓库中的代码版本不一致。

```bash
pip install -r requirements.txt
```

解压示例资产：

```bash
cd asset/objaverse
unzip plate_11.zip
```

## 🚀 快速开始

### 1. 采集演示数据

运行 [1.collect_data.ipynb](tutorials/omy/1.collect_data.ipynb)。任务是把 mug 放到 plate 上。

<img src="./media/teleop.gif" width="480" height="360" alt="teleoperation"></img>

控制方式：

- WASD: XY 平面移动
- RF: Z 轴移动
- QE: 俯仰/倾斜
- 方向键: 其余旋转
- Space: 切换夹爪开合
- Z: 重置环境并丢弃当前 episode

数据中包含多视角图像与状态、动作信息，示例格式如下：

```python
fps = 20
features = {
  "observation.image": {
    "dtype": "image",
    "shape": (256, 256, 3),
    "names": ["height", "width", "channels"],
  },
  "observation.wrist_image": {
    "dtype": "image",
    "shape": (256, 256, 3),
    "names": ["height", "width", "channels"],
  },
  "observation.state": {
    "dtype": "float32",
    "shape": (6,),
    "names": ["state"],
  },
  "action": {
    "dtype": "float32",
    "shape": (7,),
    "names": ["action"],
  },
  "obj_init": {
    "dtype": "float32",
    "shape": (6,),
    "names": ["obj_init"],
  },
}
```

采集后的数据会保存到 `./demo_data`，目录结构类似：

```text
.
├── data
│   └── chunk-000
│       ├── episode_000000.parquet
│       └── ...
└── meta
  ├── episodes.jsonl
  ├── info.json
  ├── stats.json
  └── tasks.jsonl
```

仓库中还提供了 [示例数据](./demo_data_example/) 便于直接跑通流程。

### 2. 回放数据

运行 [2.visualize_data.ipynb](tutorials/omy/2.visualize_data.ipynb)。

<img src="./media/data.gif" width="480" height="360" alt="dataset playback"></img>

这个步骤会在重建的仿真场景里回放动作，并显示数据集中对应的叠加图像。

### 3. 训练 ACT

运行 [3.train.ipynb](tutorials/omy/3.train.ipynb)。通常需要约 30 到 60 分钟，具体取决于数据量和显卡性能。

训练完成后，checkpoint 会保存在 `./ckpt/act_y`。

<img src="./media/inference.png" width="480" height="360" alt="act inference"></img>

如果你遇到如下报错：

```text
PicklingError: Can't pickle <function <lambda> at ...>: attribute lookup <lambda> on __main__ failed
```

把 DataLoader 的 `num_workers` 改成 `0` 即可。

### 4. 部署 ACT

运行 [4.deploy.ipynb](tutorials/omy/4.deploy.ipynb)。如果你不打算本地训练，也可以直接下载已有 checkpoint 进行部署。

<img src="./media/rollout.gif" width="480" height="360" alt="act rollout"></img>

### 5. 语言条件环境

- [5.language_env.ipynb](tutorials/omy/5.language_env.ipynb): 采集语言条件数据
- [6.visualize_data.ipynb](tutorials/omy/6.visualize_data.ipynb): 可视化采集数据

<img src="./media/data_v2.gif" width="480" height="360" alt="language conditioned data"></img>

## 🤗 pi_0 与 SmolVLA

### pi_0

- 训练入口：[train_model.py](train_model.py)
- 配置文件：[pi0_omy.yaml](tutorials/omy/configs/pi0_omy.yaml)
- 部署 notebook：[7.pi0.ipynb](tutorials/omy/7.pi0.ipynb)

训练命令：

```bash
python train_model.py --config_path=tutorials/omy/configs/pi0_omy.yaml
```

训练日志与 rollout 示例：

<img src="./media/rollout2.gif" width="480" height="360" alt="pi0 rollout"></img>
<img src="./media/wandb.png" width="480" height="360" alt="pi0 wandb"></img>

### SmolVLA

- 训练入口：[train_model.py](train_model.py)
- 配置文件：[smolvla_omy.yaml](tutorials/omy/configs/smolvla_omy.yaml)
- 部署 notebook：[8.smolvla.ipynb](tutorials/omy/8.smolvla.ipynb)

训练命令：

```bash
python train_model.py --config_path=tutorials/omy/configs/smolvla_omy.yaml
```

训练日志与 rollout 示例：

<img src="./media/rollout3.gif" width="480" height="360" alt="smolvla rollout"></img>
<img src="./media/wandb2.png" width="480" height="360" alt="smolvla wandb"></img>

## 🔌 离线使用说明

如果你在没有网络的环境里运行 pi_0 或 SmolVLA，请确保相关模型文件已经放在本地，并在对应 notebook 里使用本地路径加载。这样可以避免默认从 Hugging Face Hub 拉取模型或 tokenizer。

## 🔎 参考数据与模型

- pi_0 finetuned: [Jeongeun/omy_pnp_pi0](https://huggingface.co/Jeongeun/omy_pnp_pi0)
- SmolVLA finetuned: [Jeongeun/omy_pnp_smolvla](https://huggingface.co/Jeongeun/omy_pnp_smolvla)
- Dataset: [Jeongeun/omy_pnp_language](https://huggingface.co/datasets/Jeongeun/omy_pnp_language)

## 🙏 致谢

- 机器人本体资产来自 [robotis_mujoco_menagerie](https://github.com/ROBOTIS-GIT/robotis_mujoco_menagerie/tree/main)
- [MuJoCo parser](./mujoco_env/mujoco_parser.py) 改自 [yet-another-mujoco-tutorial-v3](https://github.com/sjchoi86/yet-another-mujoco-tutorial-v3)
- 训练与数据处理流程参考了 [LeRobot examples](https://github.com/huggingface/lerobot/tree/main/examples)
- plate 与 mug 资产来自 [Objaverse](https://objaverse.allenai.org/)

## 📝 说明

本仓库为个人复现与学习项目，不代表原始项目官方仓库。
## SO-101 Windows 工作台 / Windows workbench

使用 Python 3.12，在项目根目录创建 `.env-act`，安装下列工作台依赖后，双击 `Start_SO101_Workflow.vbs`。

Use Python 3.12 and run these commands from the repository root to create the workbench environment. Then double-click `Start_SO101_Workflow.vbs`.

```powershell
py -3.12 -m venv .env-act
.\.env-act\Scripts\python.exe -m pip install ".\act_demo\odsc\vendor\lerobot-7521ab48cb55dd04cbd2961820ae766b0f1f7e3b[feetech,smolvla]" mujoco glfw
```

桌面键盘练习可以直接启动。使用 SmolVLA 时，在工作台填写 **SmolVLM2 骨干目录**，或将骨干模型文件放入 `so101_runs/base_models/SmolVLM2-500M-Video-Instruct`。推理时另行选择训练输出的 `pretrained_model`。

Keyboard practice runs with the included scene assets. For SmolVLA, select the **SmolVLM2 backbone directory** in the workbench or place the backbone files in `so101_runs/base_models/SmolVLM2-500M-Video-Instruct`. For inference, select your trained `pretrained_model` separately.

