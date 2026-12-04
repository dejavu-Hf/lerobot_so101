# SO-101 采集、训练和真机推理 / SO-101 recording, training and live inference

在本目录双击对应的 `Start_*.vbs`，选择设备、数据集或权重后点击开始。Python 源码与启动文件放在一起，工作台也使用这些入口。 / Double-click a `Start_*.vbs` in this directory, select your hardware, dataset or checkpoint, and start the task. The desktop panel runs the same Python entry points.

| 用途 / Task | Windows 双击入口 / Double-click | Python 脚本 / Script |
| --- | --- | --- |
| 主从臂采集 / Leader–follower recording | [Start_Record.vbs](Start_Record.vbs) | [record.py](record.py) |
| ACT 训练 / ACT training | [Start_Train_ACT.vbs](Start_Train_ACT.vbs) | [train_act.py](train_act.py) |
| SmolVLA 微调 / SmolVLA fine-tuning | [Start_Train_SmolVLA.vbs](Start_Train_SmolVLA.vbs) | [train_smolvla.py](train_smolvla.py) |
| ACT 真机推理 / ACT live inference | [Start_Infer_ACT.vbs](Start_Infer_ACT.vbs) | [infer_act.py](infer_act.py) |
| SmolVLA 真机推理 / SmolVLA live inference | [Start_Infer_SmolVLA.vbs](Start_Infer_SmolVLA.vbs) | [infer_smolvla.py](infer_smolvla.py) |

采集的数据可供两种模型训练。ACT 默认初始化新策略。SmolVLA 默认从 `lerobot/smolvla_base` 微调，首次需要下载基础模型及相关处理器文件。脚本会根据数据集映射单相机 `front → camera1` 或双相机 `top → camera1`、`wrist → camera2`，推理页使用对应布局。推理时选择训练结果里的 `pretrained_model`，任务描述沿用示范采集所用的文本。 [SmolVLA 官方说明](https://huggingface.co/docs/lerobot/smolvla)

Both policies can use the same recordings. ACT initializes a new policy by default. SmolVLA fine-tunes `lerobot/smolvla_base` and may download the base model and processor files the first time. The script maps camera names for the selected layout. For live inference, select the saved `pretrained_model` and reuse the task description from recording.

数据保存在项目的 `so101_runs/datasets/`，训练权重在 `so101_runs/models/`，评估数据在 `so101_runs/evaluations/`。设备标定见[中英双语工作台说明](../../docs/SO101_图形工作台.md)。

Datasets, checkpoints and recordings are saved under the project's `so101_runs/datasets/`, `so101_runs/models/` and `so101_runs/evaluations/`. See the [desktop guide](../../docs/SO101_图形工作台.md) for hardware calibration.

## 脚本使用说明 / Python entry points

使用项目 `.env-act` 内的 Python 运行。直接运行会进入对应页面，传入参数则直接执行对应的 LeRobot 流程。采集支持 `lerobot-record` 参数，训练支持 `lerobot-train` 参数，推理支持 `lerobot-rollout` 参数。用 `--help` 查看参数。

Use the project's `.env-act` interpreter. Running a script without arguments opens its desktop page. With arguments it runs the corresponding LeRobot workflow directly. Use `--help` to list the options for recording, training or rollout.

本机使用 CPU 对测试数据完成了 ACT 与 SmolVLA 的单步训练和权重保存，SmolVLA 保存后的权重可离线输出六个关节动作。真机采集和机械臂动作仍需连接设备后验收。 / Local CPU smoke tests covered single-step checkpoint generation for both policies and post-training offline inference for SmolVLA. Recording and motor execution require validation on connected hardware.
