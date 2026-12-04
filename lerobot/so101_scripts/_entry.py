"""Shared runtime for the standalone SO-101 scripts."""

import importlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "so101_runs"
SMOLVLA_BASE = "lerobot/smolvla_base"
SMOLVLA_REVISION = "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"
IMAGE_PREFIX = "observation.images."
CAMERA_ORDER = ("front", "top", "wrist")


def smolvla_camera_map(image_features):
    """Map recorded camera names to the pretrained SmolVLA camera slots."""
    names = {key.removeprefix(IMAGE_PREFIX) for key in image_features if key.startswith(IMAGE_PREFIX)}
    if names not in ({"front"}, {"top", "wrist"}):
        raise ValueError("SmolVLA 支持 front 单相机或 top + wrist 双相机数据。")
    ordered = (name for name in CAMERA_ORDER if name in names)
    return {f"{IMAGE_PREFIX}{name}": f"{IMAGE_PREFIX}camera{index}"
            for index, name in enumerate(ordered, 1)}


def option_value(arguments, option):
    """Read one LeRobot option, accepting either supported argument form."""
    value = None
    for index, argument in enumerate(arguments):
        if argument.startswith(option + "="):
            value = argument.split("=", 1)[1]
        elif argument == option and index + 1 < len(arguments):
            value = arguments[index + 1]
    return value


def run(operation, arguments, policy=None, *, desktop=False):
    os.environ.setdefault("HF_HOME", str(WORK / "cache" / "huggingface"))
    os.environ.setdefault("TORCH_HOME", str(WORK / "cache" / "torch"))
    arguments = list(arguments)
    device = None
    resume = option_value(arguments, "--resume") == "true"

    if "--help" not in arguments and "-h" not in arguments:
        if operation in ("train", "rollout"):
            print(f"Python 环境 {sys.executable}", flush=True)
        device = option_value(arguments, "--device") or option_value(arguments, "--policy.device")
        if device and device.split(":")[0] == "cuda":
            cuda_runtime = ROOT / ".cuda-runtime"
            if (Path(sys.prefix).resolve() == (ROOT / ".env-act").resolve()
                    and (cuda_runtime / "torch" / "__init__.py").is_file()):
                sys.path.insert(0, str(cuda_runtime))
            import torch

            if not torch.cuda.is_available():
                raise ValueError(f"已选择 CUDA，但当前 PyTorch {torch.__version__} 无法使用 NVIDIA GPU。")
            gpu = torch.device(device)
            torch.empty(1, device=gpu)
            print(f"运行设备 CUDA | {torch.cuda.get_device_name(gpu)} | PyTorch {torch.__version__}", flush=True)
        elif operation == "train" and device:
            print(f"运行设备 {device.upper()}", flush=True)
        if policy == "smolvla" and operation in ("train", "rollout"):
            sys.path.insert(0, str(ROOT))
            from act_demo.odsc.smolvla_backbone import resolve_backbone

            configured = option_value(arguments, "--policy.vlm_model_name")
            backbone = resolve_backbone(configured)
            if configured is None:
                arguments.append(f"--policy.vlm_model_name={backbone}")
            if option_value(arguments, "--policy.load_vlm_weights") is None:
                arguments.append("--policy.load_vlm_weights=true")
            print(f"SmolVLM2 骨干目录 {backbone}", flush=True)
        if operation == "train" and policy == "act" and not resume:
            if option_value(arguments, "--policy.path") is None:
                arguments.extend(["--policy.type=act"])
        elif operation == "train" and policy == "smolvla" and not resume:
            if option_value(arguments, "--rename_map") is None:
                dataset_root = option_value(arguments, "--dataset.root")
                if not dataset_root:
                    raise ValueError("SmolVLA 需要指定本地数据集目录或显式提供 --rename_map。")
                info = json.loads((Path(dataset_root) / "meta/info.json").read_text(encoding="utf-8"))
                arguments.append("--rename_map=" + json.dumps(smolvla_camera_map(info["features"])))
            if option_value(arguments, "--policy.path") is None:
                from huggingface_hub import snapshot_download

                print("检查本地 SmolVLA 基础权重缓存…", flush=True)
                checkpoint = snapshot_download(SMOLVLA_BASE, revision=SMOLVLA_REVISION,
                                               allow_patterns=["*.json", "*.safetensors"])
                # Pass an absolute folder so Windows cannot turn the Hub ID into a backslash path.
                arguments.extend([f"--policy.path={checkpoint}", "--policy.input_features=null"])
        elif operation == "rollout" and policy:
            model_dir = option_value(arguments, "--policy.path")
            if not model_dir:
                raise ValueError("请选择本地 pretrained_model 目录。")
            config = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
            if config.get("type") != policy or config.get("repo_id") == "pepijn223/odsc-so101-act":
                raise ValueError(f"请选择为真机准备的 {policy} 检查点。")
            if policy == "smolvla" and option_value(arguments, "--rename_map") is None:
                train_config = Path(model_dir) / "train_config.json"
                if train_config.is_file():
                    saved = json.loads(train_config.read_text(encoding="utf-8"))
                    if saved.get("rename_map"):
                        arguments.append("--rename_map=" + json.dumps(saved["rename_map"]))
            if option_value(arguments, "--duration") is None:
                arguments.append("--duration=10")
        defaults = {"record": ("--dataset.push_to_hub", "false"),
                    "train": ("--policy.push_to_hub", "false")}
        if operation in defaults:
            option, value = defaults[operation]
            if option_value(arguments, option) is None:
                arguments.append(f"{option}={value}")

    sys.argv = [f"lerobot-{operation}", *arguments]
    tool = importlib.import_module(f"lerobot.scripts.lerobot_{operation}")
    if operation == "train" and device and device.split(":")[0] == "cuda":
        make_accelerator = tool.make_accelerator

        def require_cuda(config):
            accelerator = make_accelerator(config)
            if accelerator.device.type != "cuda":
                raise RuntimeError(f"已选择 CUDA，但训练器分配了 {accelerator.device}。")
            print(f"训练器实际设备 {accelerator.device}", flush=True)
            return accelerator

        tool.make_accelerator = require_cuda
    if desktop:
        sys.path.insert(0, str(ROOT))
        from act_demo.odsc.hardware.workflow_worker import run_with_gui

        run_with_gui(operation, tool)
    else:
        tool.main()


def entry(operation, policy=None):
    arguments = sys.argv[1:]
    if not arguments:
        sys.path.insert(0, str(ROOT))
        from act_demo.odsc.hardware.workflow_ui import main

        main(initial_tab=operation, initial_policy=policy)
        return
    desktop = arguments[:1] == ["--desktop-worker"]
    try:
        run(operation, arguments[1:] if desktop else arguments, policy, desktop=desktop)
    except (ValueError, OSError, KeyError) as error:
        raise SystemExit(str(error)) from error
