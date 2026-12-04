"""Load a local ACT checkpoint and run inference for simulation or offline replay."""

import numpy as np
import torch
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.utils import prepare_observation_for_inference
from lerobot.processor.factory import load_pretrained_policy_processors


class ACTInference:
    def __init__(self, checkpoint, device="auto"):
        if not (checkpoint / "model.safetensors").is_file():
            raise ValueError(f"Missing local model.safetensors in {checkpoint}")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable in this PyTorch environment. Use --device cpu.")
        self.device = torch.device(device)
        if device == "cpu":
            torch.set_num_threads(4)
        config = ACTPolicy.config_class.from_pretrained(
            checkpoint, local_files_only=True, cli_overrides=[f"--device={device}"]
        )
        if not isinstance(config, ACTPolicy.config_class):
            raise ValueError(f"Expected an ACT checkpoint in {checkpoint}")
        config.pretrained_backbone_weights = None  # Full checkpoint includes the backbone.
        self.policy = ACTPolicy.from_pretrained(
            checkpoint, config=config, strict=True, local_files_only=True
        )
        self.preprocessor, self.postprocessor = load_pretrained_policy_processors(
            checkpoint, preprocessor_overrides={"device_processor": {"device": device}}
        )
        self.config = config

    def reset_processors(self):
        self.preprocessor.reset()
        self.postprocessor.reset()

    def prepare(self, observation):
        return self.preprocessor(prepare_observation_for_inference(dict(observation), self.device))

    @torch.inference_mode()
    def predict(self, batch):
        return self.policy.predict_action_chunk(batch)

    def action_at(self, chunk, index):
        action = self.postprocessor(chunk[:, index]).squeeze(0).detach().cpu().numpy()
        if action.shape != (6,) or not np.isfinite(action).all():
            raise ValueError(f"Expected six finite SO-101 joint targets, got {action}")
        return action
