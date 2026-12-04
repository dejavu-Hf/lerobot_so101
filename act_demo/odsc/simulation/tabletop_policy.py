"""Checkpoint inference for the SO-101 tabletop camera and joint conventions."""

from pathlib import Path

import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.policies.utils import prepare_observation_for_inference

from ..smolvla_backbone import resolve_backbone


class TabletopPolicy:
    def __init__(self, path, device, size, backbone_dir=None):
        path = Path(path).resolve()
        self.device = torch.device(device)
        if self.device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError(f"已选择 CUDA，但当前 PyTorch {torch.__version__} 无法使用 NVIDIA GPU。")
            torch.empty(1, device=self.device)
            print(f"Tabletop inference CUDA | {torch.cuda.get_device_name(self.device)}", flush=True)
        self.config = config = PreTrainedConfig.from_pretrained(
            path, local_files_only=True, cli_overrides=[f"--device={device}"]
        )
        if config.type not in {"act", "smolvla"}:
            raise ValueError("The tabletop simulator supports ACT or SmolVLA checkpoints.")
        if config.repo_id == "pepijn223/odsc-so101-act":
            raise ValueError("This checkpoint is paired with the ODSC tray scene. Select ODSC in the workbench.")
        if getattr(config, "use_relative_actions", False):
            raise ValueError("Tabletop inference expects six absolute joint targets in radians.")
        if config.type == "act":
            config.pretrained_backbone_weights = None
        else:
            config.rtc_config = None
        image_keys = ("observation.images.top", "observation.images.wrist")
        slots = ("observation.images.camera1", "observation.images.camera2")
        self.rename = dict(zip(image_keys, slots)) if set(config.image_features) == set(slots) else {}
        expected = {self.rename.get(key, key) for key in image_keys}
        if set(config.image_features) != expected or any(tuple(feature.shape) != (3, size, size)
                                                         for feature in config.image_features.values()):
            raise ValueError(f"Checkpoint must use tabletop top/wrist {size}×{size} RGB views.")
        if (tuple(config.input_features["observation.state"].shape) != (6,)
                or tuple(config.output_features["action"].shape) != (6,)):
            raise ValueError("Checkpoint must use six simulated joint positions and six targets.")

        if config.type == "smolvla":
            backbone = resolve_backbone(backbone_dir)
            config.vlm_model_name = str(backbone)
            config.load_vlm_weights = True
            print(f"Loading SmolVLM backbone from {backbone}", flush=True)
        self.policy = get_policy_class(config.type).from_pretrained(
            path, config=config, strict=True, local_files_only=True
        )
        if (config.type == "smolvla" and self.device.type == "cuda"
                and torch.cuda.get_device_capability(self.device)[0] < 8):
            self.policy.model.vlm_with_expert.vlm.float()
        self.pre, self.post = make_pre_post_processors(
            config, pretrained_path=path,
            preprocessor_overrides={"device_processor": {"device": device},
                                    "rename_observations_processor": {"rename_map": self.rename}},
        )

    def reset(self):
        self.policy.reset()
        self.pre.reset()
        self.post.reset()

    def configure_rtc(self, enabled):
        if self.config.type != "smolvla":
            return None
        from lerobot.policies.rtc.action_queue import ActionQueue
        from lerobot.policies.rtc.configuration_rtc import RTCConfig

        self.config.rtc_config = (
            RTCConfig(execution_horizon=self.config.chunk_size) if enabled else None
        )
        self.policy.init_rtc_processor()
        return ActionQueue(self.config.rtc_config) if enabled else None

    @torch.inference_mode()
    def predict(self, observation, task):
        batch = self.pre(prepare_observation_for_inference(dict(observation), self.device, task=task))
        chunk = self.policy.predict_action_chunk(batch)
        return [self.post(action).squeeze(0).cpu().numpy()
                for action in chunk[:, :self.config.n_action_steps].unbind(dim=1)]

    @torch.no_grad()
    def predict_rtc(self, observation, task, prefix, delay):
        batch = self.pre(prepare_observation_for_inference(dict(observation), self.device, task=task))
        chunk = self.policy.predict_action_chunk(batch, prev_chunk_left_over=prefix, inference_delay=delay)
        return chunk.squeeze(0).clone(), self.post(chunk).squeeze(0).cpu()
