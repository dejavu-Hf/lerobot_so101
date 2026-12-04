"""Append complete tabletop demonstration episodes to a local dataset."""

import json
from pathlib import Path
import re

from filelock import FileLock, Timeout

FPS = 20
SIZE = 384
VIEWS = (("top", "top"), ("wrist", "egocentric"))


def dataset_features(joints):
    features = {key: {"dtype": "float32", "shape": (6,), "names": joints}
                for key in ("observation.state", "action")}
    for name, _ in VIEWS:
        features[f"observation.images.{name}"] = {
            "dtype": "image", "shape": (SIZE, SIZE, 3), "names": ["height", "width", "channels"]
        }
    return features


def existing_info(directory):
    if not directory.exists():
        return None
    metadata = directory / "meta" / "info.json"
    if not metadata.is_file():
        raise ValueError("已有目录缺少 meta/info.json。请选择桌面放盘数据集根目录或填写新路径。")
    info = json.loads(metadata.read_text(encoding="utf-8"))
    if info.get("robot_type") != "so101_tabletop" or not info.get("codebase_version", "").startswith("v3."):
        raise ValueError("请选择 SO-101 桌面放盘录制生成的 LeRobot v3 数据集。")
    return info


class TabletopRecorder:
    def __init__(self, directory, joints):
        self.directory = Path(directory).resolve()
        self.features = dataset_features(joints)
        self.directory.parent.mkdir(parents=True, exist_ok=True)
        self.lock = FileLock(self.directory.parent / f".{self.directory.name}.tabletop.lock", timeout=0)
        self.dataset = None

    def start(self):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        try:
            self.lock.acquire()
        except Timeout as exc:
            raise ValueError("此数据集正在另一个仿真窗口录制。") from exc
        try:
            info = existing_info(self.directory)
            name = re.sub(r"[^a-zA-Z0-9_-]", "-", self.directory.name).strip("-_") or "tabletop"
            repo_id = f"local/{name}"
            if info is None:
                self.dataset = LeRobotDataset.create(repo_id, FPS, self.features, self.directory,
                                                     robot_type="so101_tabletop", use_videos=False,
                                                     image_writer_threads=2)
            else:
                features = info["features"]
                if info["fps"] != FPS or any(
                    tuple(features.get(key, {}).get("shape", ())) != expected["shape"]
                    or features[key].get("dtype") != expected["dtype"]
                    or features[key].get("names") != expected["names"]
                    for key, expected in self.features.items()
                ):
                    raise ValueError("相机尺寸、帧率或关节字段与当前桌面放盘场景不匹配。")
                self.dataset = LeRobotDataset.resume(repo_id, root=self.directory,
                                                     video_backend="pyav", image_writer_threads=2)
        except BaseException:
            self.lock.release()
            raise

    def finish(self, save):
        if self.dataset is None:
            return
        try:
            if self.dataset.has_pending_frames():
                if save:
                    self.dataset.save_episode()
                else:
                    self.dataset.clear_episode_buffer()
        finally:
            try:
                self.dataset.finalize()
            finally:
                self.dataset = None
                self.lock.release()
