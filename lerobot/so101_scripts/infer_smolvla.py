"""Run a fine-tuned SmolVLA checkpoint on a calibrated SO-101 follower."""

from _entry import entry

if __name__ == "__main__":
    entry("rollout", "smolvla")
