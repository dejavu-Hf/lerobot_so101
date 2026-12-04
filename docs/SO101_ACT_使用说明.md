# Windows 原生 SO-101 ACT 推理 / SO-101 ACT inference on Windows

在资源管理器中打开 `E:\leafhe\code\Lerobot-Mujoco`，双击 `Start_SO101_ACT.cmd`。窗口打开后，用鼠标左键拖动任意一个物体到抓取垫上，按回车试抓。单击物体也可以选为目标。每轮结束后，机械臂自动回到起始姿态，物体留在本轮结束的位置。可以把托盘里的物体拖回抓取垫，也可以换一个目标。窗口打开期间，ACT 权重只加载一次。

In File Explorer, open `E:\leafhe\code\Lerobot-Mujoco` and double-click `Start_SO101_ACT.cmd`. Left-drag any object onto the pickup mat and press Enter to start a trial. You can also click an object to select it. After each trial, the arm returns to its start pose and the objects keep their final positions. Drag an object back out of the tray or pick another target. ACT weights are loaded once per window.

| 键 / Key | 操作 / Action |
| --- | --- |
| 鼠标左键 / Left mouse button | 单击选中，按住拖动物体 / Click to select, hold to drag |
| 方向键 / Arrow keys | 微调当前目标，每次 1 厘米 / Nudge the selected object by 1 cm |
| 回车 / Enter | 从当前位置开始抓取 / Start ACT from the current position |
| `M` | 所有物体和机械臂恢复预设 / Restore the original scene preset |
| `P` | 暂停或继续 / Pause or resume |
| `R` | 恢复上轮开始时的摆放并重跑 / Restore and replay the last trial |
| `1` / `2` / `3` / `4` / `5` | 全景 / 俯视 / 手腕 / 广角 / 近景 · Overview / top / wrist / wide / inspection |
| `Q` | 退出 / Quit |

先点击 MuJoCo 窗口，再使用快捷键。黄色圆环标出当前目标。把其他物体留在抓取垫外，效果更接近训练预设。按回车后，窗口会在等待模型输出时显示 `Computing ACT actions...`。每轮结束后，终端会打印 `"success": true` 或 `false`。

Focus the MuJoCo window before using the shortcuts. The yellow ring marks the selected target. Keeping the other objects off the pickup mat better matches the training setup. After Enter, the window displays `Computing ACT actions...` while waiting for the policy. The terminal prints `"success": true` or `false` after each trial.

## PowerShell 命令 / PowerShell commands

```powershell
# 进入项目目录 / Open the project directory
Set-Location 'E:\leafhe\code\Lerobot-Mujoco'

# 默认胶带场景 / Run the default tape preset
.\Start_SO101_ACT.cmd

# 换成瓶子 / Run the bottle preset
.\Start_SO101_ACT.cmd --object bottle

# 隐藏窗口并在终端输出结果 / Run without a viewer and print the result
.\Start_SO101_ACT.cmd --headless

# 查看可用参数 / List available options
.\Start_SO101_ACT.cmd --help
```

支持 `tape`、`bottle`、`socket`、`screwdriver`、`bracket`。选择物体时会采用作者给出的布局和种子，可通过 `--layout` 和 `--seed` 修改。换物体或初始位置会影响抓取成功率。

The five objects are `tape`, `bottle`, `socket`, `screwdriver`, and `bracket`. Each uses the author's preset layout and seed unless overridden with `--layout` or `--seed`. Success varies by object and starting pose.

## 本机验证 / Local verification

默认胶带预设在 Windows 上通过了带窗口和无窗口的 CPU 测试。带窗口一轮在第 393 个控制步成功，用时约 22 秒。终端结果包含 `"success": true` 和 `"tray_floor_contact": true`。当前环境使用 Python 3.12、MuJoCo 3.3.1 和 PyTorch 2.8 CPU 版。

The default tape preset passed both the viewer and headless CPU tests on Windows. With the viewer open, it succeeded at control step 393 in about 22 seconds. The result included `"success": true` and `"tray_floor_contact": true`. The installed environment uses Python 3.12, MuJoCo 3.3.1, and PyTorch 2.8 CPU.

## 模型与场景 / Model and scene

- [simulation/run_sim.py](../act_demo/odsc/simulation/run_sim.py) 执行 MuJoCo 仿真，由 `Start_SO101_ACT.cmd` 启动。 / Runs MuJoCo simulation and is launched by `Start_SO101_ACT.cmd`.
- [shared/act_policy.py](../act_demo/odsc/shared/act_policy.py) 加载权重、处理观测并预测动作。 / Loads the checkpoint, processes observations, and predicts actions.
- [hardware/run_real.py](../act_demo/odsc/hardware/run_real.py) 目前离线回放单帧观测并输出一批动作，供后续接入真机使用。真机控制需要核对关节顺序及单位、相机标定和动作限位。 / Replays a single captured observation offline and prints an action chunk. Live hardware integration requires verified joint order and units, camera calibration, and action limits.

```powershell
# 在项目根目录回放本地观测 / Replay a local observation from the project root
.\.env-act\Scripts\python.exe -m act_demo.odsc.hardware.run_real --checkpoint 'D:\path\to\checkpoint' --observation 'D:\path\to\observation.npz'
```

NPZ 包含 `state`（按权重约定排列的六路关节位置）、`top` 与 `wrist`（尺寸与权重配置对应的 HWC、uint8 RGB 图像）。输出动作沿用所选权重的单位和关节顺序。 / The NPZ contains `state` (six joint positions in checkpoint order), plus `top` and `wrist` (HWC uint8 RGB frames at the configured sizes). Output actions use the checkpoint's joint order and units.

模型读取六个关节位置和两张 384×384 RGB 图像，按 20 Hz 执行六个关节的目标角度。该权重配套的 ODSC 场景位于 `act_demo\odsc\scene`。

The policy takes six joint positions and two 384×384 RGB images and executes six joint angle targets at 20 Hz. Its matching ODSC scene is in `act_demo\odsc\scene`.

- [ACT 权重 / ACT checkpoint](https://huggingface.co/pepijn223/odsc-so101-act/tree/e85b4e9cf7c81c251f3b6337d56cb9df32aa30b5)
- [训练场景归档 / Training scene archive](https://huggingface.co/datasets/pepijn223/odsc-so101-pick-place/tree/9c632abbcfefbd3f6c1430f8af883fc67f6c50f7/collection_source)
- [LeRobot 版本 / LeRobot revision](https://github.com/huggingface/lerobot/tree/7521ab48cb55dd04cbd2961820ae766b0f1f7e3b)
