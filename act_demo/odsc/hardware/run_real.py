"""Replay a captured SO-101 observation and print ACT actions without device I/O."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Local ACT checkpoint directory")
    parser.add_argument("--observation", type=Path, required=True, help="NPZ with state, top and wrist")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    import numpy as np
    from ..shared.act_policy import ACTInference

    try:
        with np.load(args.observation, allow_pickle=False) as captured:
            state = captured["state"].astype(np.float32)
            images = {name: captured[name] for name in ("top", "wrist")}
        if state.shape != (6,) or not np.isfinite(state).all():
            raise ValueError("state must contain six finite joint positions in checkpoint order and units")
        inference = ACTInference(args.checkpoint.resolve(), args.device)
        observation = {"observation.state": state}
        for name, pixels in images.items():
            key = f"observation.images.{name}"
            feature = inference.config.input_features.get(key)
            if feature is None:
                raise ValueError(f"Checkpoint does not declare {key}")
            channels, height, width = feature.shape
            if pixels.shape != (height, width, channels) or pixels.dtype != np.uint8:
                raise ValueError(f"{name} must be uint8 RGB with shape {(height, width, channels)}")
            observation[key] = pixels
        if set(observation) != set(inference.config.input_features):
            raise ValueError("This replay requires a checkpoint with exactly state, top and wrist inputs")
        chunk = inference.predict(inference.prepare(observation))
        actions = [inference.action_at(chunk, i).tolist()
                   for i in range(inference.config.n_action_steps)]
    except (KeyError, OSError, ValueError) as exc:
        parser.error(str(exc))

    print(json.dumps({"mode": "offline-replay", "device": inference.device.type, "actions": actions}))


if __name__ == "__main__":
    main()
