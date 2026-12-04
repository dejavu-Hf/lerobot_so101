"""Local task profiles and resumable LeRobot checkpoints."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def save_profile(path, profile):
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                prefix=".profile-", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(profile, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_profile(path):
    profile = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(profile, dict) or profile.get("version") != 1:
        raise ValueError("无法读取此版本的任务配置。")
    fields = profile.get("fields")
    if not isinstance(fields, dict) or any(not isinstance(value, str) for value in fields.values()):
        raise ValueError("任务配置中的界面选项格式错误。")
    if any(not isinstance(profile.get(key, default), type(default)) for key, default in
           (("save_eval", True), ("continuous", False), ("scene_dir", ""), ("sim_checkpoint", ""))):
        raise ValueError("任务配置中的运行选项格式错误。")
    settings = profile.get("policy_settings", {})
    if not isinstance(settings, dict) or any(
        not isinstance(values, dict) or any(not isinstance(value, str) for value in values.values())
        for values in settings.values()
    ):
        raise ValueError("任务配置中的模型参数格式错误。")
    return profile


def inspect_checkpoint(selected):
    if selected.name == "pretrained_model":
        return read_checkpoint(selected)
    if (selected / "pretrained_model").is_dir():
        return read_checkpoint(selected / "pretrained_model")

    checkpoints = selected / "checkpoints" if (selected / "checkpoints").is_dir() else selected
    candidates = sorted((path for path in checkpoints.iterdir()
                         if path.is_dir() and path.name.isdigit()),
                        key=lambda path: int(path.name), reverse=True)
    for candidate in candidates:
        try:
            return read_checkpoint(candidate / "pretrained_model")
        except (OSError, ValueError, KeyError):
            continue
    raise ValueError("没有找到可续训的完整检查点。请选择训练输出目录、编号检查点或 pretrained_model。")


def read_checkpoint(model):
    config_file = model / "train_config.json"
    state = model.parent / "training_state"
    files = (model / "model.safetensors", config_file, state / "training_step.json",
             state / "optimizer_param_groups.json", state / "optimizer_state.safetensors",
             state / "rng_state.safetensors")
    for item in files:
        if not item.is_file():
            raise ValueError(f"此检查点缺少续训文件\n{item}")
    config = json.loads(config_file.read_text(encoding="utf-8"))
    saved = json.loads((state / "training_step.json").read_text(encoding="utf-8"))
    policy = config["policy"]["type"]
    if policy not in ("act", "smolvla"):
        raise ValueError(f"工作台支持 ACT 与 SmolVLA 续训，所选模型是 {policy}。")
    if config.get("scheduler") and not (state / "scheduler_state.json").is_file():
        raise ValueError(f"此检查点缺少学习率调度器状态\n{state}")
    return config_file.resolve(), int(saved["step"]), config
