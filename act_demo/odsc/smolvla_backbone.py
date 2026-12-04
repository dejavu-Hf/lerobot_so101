"""Resolve the local vision-language backbone used by SO-101 SmolVLA."""

from pathlib import Path

DEFAULT_BACKBONE = (
    Path(__file__).resolve().parents[2] / "so101_runs" / "base_models" / "SmolVLM2-500M-Video-Instruct"
)


def resolve_backbone(directory=None):
    path = Path(directory).expanduser().resolve() if directory else DEFAULT_BACKBONE
    if not (path / "config.json").is_file() or not any(
        (path / name).is_file() for name in ("model.safetensors", "model.safetensors.index.json")
    ):
        raise ValueError(f"SmolVLM2 骨干目录缺少配置或权重文件：{path}")
    return path
