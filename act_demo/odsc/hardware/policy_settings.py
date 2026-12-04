"""Editable model arguments exposed by the SO-101 workbench."""

import json
import math


POSITIVE_INT = (int, "正整数")
POSITIVE_FLOAT = (float, "大于 0 的数")

FIELDS = {
    ("train", "act"): (
        ("optimizer_lr", "学习率", POSITIVE_FLOAT),
        ("optimizer_lr_backbone", "视觉骨干学习率", POSITIVE_FLOAT),
        ("chunk_size", "动作块长度", POSITIVE_INT),
        ("n_action_steps", "每次推理执行步数", POSITIVE_INT),
    ),
    ("train", "smolvla"): (
        ("optimizer_lr", "学习率", POSITIVE_FLOAT),
        ("chunk_size", "动作块长度", POSITIVE_INT),
        ("n_action_steps", "每次推理执行步数", POSITIVE_INT),
        ("freeze_vision_encoder", "冻结视觉编码器", ("true", "false")),
        ("train_expert_only", "仅训练动作专家", ("true", "false")),
    ),
    ("infer", "act"): (
        ("n_action_steps", "每次推理执行步数", POSITIVE_INT),
        ("temporal_ensemble_coeff", "时序融合系数", POSITIVE_FLOAT),
    ),
    ("infer", "smolvla"): (
        ("n_action_steps", "每次推理执行步数", POSITIVE_INT),
        ("num_steps", "去噪迭代次数", POSITIVE_INT),
    ),
}

TRAIN_DEFAULTS = {
    "act": {"optimizer_lr": 1e-5, "optimizer_lr_backbone": 1e-5,
            "chunk_size": 100, "n_action_steps": 100},
    "smolvla": {"optimizer_lr": 1e-4, "chunk_size": 50, "n_action_steps": 50,
                "freeze_vision_encoder": True, "train_expert_only": True},
}


def parse_overrides(phase, policy, fields, defaults):
    overrides = {}
    for name, label, kind in FIELDS[phase, policy]:
        value = fields.get(name, "").strip()
        if not value:
            continue
        if kind[0] in (int, float):
            parse, description = kind
            try:
                parsed = parse(value)
                if parsed <= 0 or not math.isfinite(parsed):
                    raise ValueError
            except (ValueError, OverflowError):
                raise ValueError(f"{label}（{name}）应为{description}。") from None
        else:
            if value not in kind:
                raise ValueError(f"{label}（{name}）请选择 true 或 false。")
            parsed = value == "true"
        overrides[name] = parsed

    effective = {**defaults, **overrides}
    chunk_size = effective.get("chunk_size")
    action_steps = effective.get("n_action_steps")
    if chunk_size is not None and action_steps is not None and action_steps > chunk_size:
        raise ValueError("每次推理执行步数不能大于动作块长度。")
    if policy == "act" and effective.get("temporal_ensemble_coeff") is not None:
        if action_steps != 1 or effective.get("use_relative_actions"):
            raise ValueError("ACT 时序融合要求每次执行 1 步，并使用绝对动作。")
    return overrides


def cli_overrides(overrides):
    return [f"--policy.{name}={json.dumps(value)}" for name, value in overrides.items()]
