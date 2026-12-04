"""Fine-tune SmolVLA on a local SO-101 dataset."""

from _entry import entry

if __name__ == "__main__":
    entry("train", "smolvla")
