"""Inspect local LeRobot recordings from the desktop workbench."""

from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from io import BytesIO
import json
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, ttk

from .dataset_plot import EpisodePlot

STATE = "observation.state"
ACTION = "action"


@dataclass
class FramePreview:
    task: str
    image: object
    resolution: tuple[int, int] | None
    timestamp: float | None
    state: tuple[float, ...]
    action: tuple[float, ...]


def vector(values):
    if values is None:
        return ()
    import numpy as np

    return tuple(float(value) for value in np.asarray(values).reshape(-1))


def format_joints(frame, features):
    def named_values(key, values):
        names = features.get(key, {}).get("names")
        if isinstance(names, list) and len(names) == len(values) and all(isinstance(name, str) for name in names):
            return dict(zip(names, values))
        return None

    state = named_values(STATE, frame.state)
    action = named_values(ACTION, frame.action)
    if state is not None and action is not None:
        names = dict.fromkeys([*state, *action])
        return [(name, state.get(name), action.get(name)) for name in names]

    def label(key, named, values, index):
        if index >= len(values):
            return ""
        if named is not None:
            return tuple(named)[index]
        return f"{key}[{index}]"

    rows = []
    for index in range(max(len(frame.state), len(frame.action))):
        left = label("state", state, frame.state, index)
        right = label("action", action, frame.action, index)
        description = " / ".join(item for item in (left, right) if item)
        rows.append((description, frame.state[index] if left else None, frame.action[index] if right else None))
    return rows


class LegacyDataset:
    """Read the per-episode Parquet files produced by the OMY notebooks."""

    def __init__(self, root, info):
        self.root = root.resolve()
        self.info = info
        self.fps = info["fps"]
        self.camera_keys = [key for key, feature in info["features"].items()
                            if feature["dtype"] in ("image", "video")]
        self.tasks = {row["task_index"]: row["task"] for row in self.read_jsonl("tasks.jsonl")}
        self.episodes = {}
        self.rows = []
        self.ends = []
        end = 0
        for row in sorted(self.read_jsonl("episodes.jsonl"), key=lambda item: item["episode_index"]):
            if row["length"] <= 0:
                continue
            start, end = end, end + row["length"]
            self.episodes[str(row["episode_index"])] = (start, end)
            self.rows.append(row)
            self.ends.append(end)
        self.cached_group = None

    def read_jsonl(self, name):
        with (self.root / "meta" / name).open(encoding="utf-8") as source:
            return [json.loads(line) for line in source if line.strip()]

    def episode_path(self, template, episode, **kwargs):
        path = self.root / template.format(episode_index=episode,
                                           episode_chunk=episode // self.info["chunks_size"], **kwargs)
        path = path.resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("数据集元数据指向目录之外的文件。")
        return path

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def signal_columns(self, start, columns):
        from pyarrow.parquet import ParquetFile

        episode = self.rows[bisect_right(self.ends, start)]["episode_index"]
        parquet = ParquetFile(self.episode_path(self.info["data_path"], episode))
        return parquet.read(columns=columns).to_pydict()

    def preview_frame(self, index, camera):
        from PIL import Image
        from pyarrow.parquet import ParquetFile

        episode_slot = bisect_right(self.ends, index)
        episode = self.rows[episode_slot]
        offset = index - (self.ends[episode_slot - 1] if episode_slot else 0)
        episode_id = episode["episode_index"]
        storage = self.info["features"][camera]["dtype"] if camera else None
        key = (episode_id, camera)
        if self.cached_group and self.cached_group[0] == key and self.cached_group[1] <= offset < self.cached_group[2]:
            _, first, _, group = self.cached_group
        else:
            parquet = ParquetFile(self.episode_path(self.info["data_path"], episode_id))
            first = 0
            for group_id in range(parquet.num_row_groups):
                end = first + parquet.metadata.row_group(group_id).num_rows
                if offset < end:
                    columns = [name for name in ("timestamp", "task_index", STATE, ACTION)
                               if name in parquet.schema_arrow.names]
                    if storage == "image":
                        columns.append(camera)
                    group = parquet.read_row_group(group_id, columns=columns)
                    self.cached_group = (key, first, end, group)
                    break
                first = end
            else:
                raise ValueError(f"回合 {episode_id} 的帧数与元数据不一致。")
        frame = group.slice(offset - first, 1).to_pylist()[0]
        task = self.tasks.get(frame.get("task_index"), next(iter(episode.get("tasks", [])), ""))
        image = None
        if storage == "image":
            payload = (frame.get(camera) or {}).get("bytes")
            if payload:
                with Image.open(BytesIO(payload)) as source:
                    image = source.convert("RGB")
        elif storage == "video":
            from lerobot.datasets.video_utils import decode_video_frames

            video = self.episode_path(self.info["video_path"], episode_id, video_key=camera)
            pixels = decode_video_frames(video, [frame["timestamp"]], 0.5 / self.fps,
                                         backend="pyav", return_uint8=True)[0]
            image = Image.fromarray(pixels.permute(1, 2, 0).numpy())
        return frame, task, image


def open_dataset(root):
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    version = info.get("codebase_version", "")
    if not version.startswith(("v2.", "v3.")):
        raise ValueError(f"无法读取 LeRobot 数据集版本 {version or '未知'}。")
    if not info.get("total_episodes") or not any((root / "data").rglob("*.parquet")):
        raise ValueError("这个目录还没有已保存的回合。请等采集完成后再打开。")
    if version.startswith("v2."):
        dataset = LegacyDataset(root, info)
        if not dataset.episodes:
            raise ValueError("没有可预览的回合。")
        return dataset, dataset.episodes, dataset.camera_keys, info

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset("local/preview", root=root, download_videos=False,
                             video_backend="pyav", return_uint8=True)
    episodes = {str(row["episode_index"]): (row["dataset_from_index"], row["dataset_to_index"])
                for row in dataset.meta.episodes if row["dataset_to_index"] > row["dataset_from_index"]}
    camera_keys = list(dataset.meta.camera_keys)
    if not episodes:
        raise ValueError("没有可预览的回合。")
    return dataset, episodes, camera_keys, info


def decode_frame(dataset, index, camera):
    if isinstance(dataset, LegacyDataset):
        frame, task, image = dataset.preview_frame(index, camera)
    else:
        frame = dataset[index]
        task = frame.get("task") or ""
        image = None
        if camera and camera in frame:
            import numpy as np
            from PIL import Image

            pixels = frame[camera].detach().cpu().permute(1, 2, 0).numpy()
            # Arrow image columns can still be returned as [0, 1] floats.
            if np.issubdtype(pixels.dtype, np.floating):
                pixels = np.rint(np.clip(pixels, 0, 1) * 255).astype(np.uint8)
            image = Image.fromarray(pixels)

    resolution = image.size if image is not None else None
    if image is not None:
        image.thumbnail((390, 215))
    timestamp = frame.get("timestamp")
    return FramePreview(str(task), image, resolution, float(timestamp) if timestamp is not None else None,
                        vector(frame.get(STATE)), vector(frame.get(ACTION)))


def episode_signals(dataset, start, end, features):
    keys = [key for key in (STATE, ACTION) if key in features]
    if not keys:
        return {}
    if isinstance(dataset, LegacyDataset):
        columns = dataset.signal_columns(start, keys)
    else:
        columns = dataset.select_columns(keys).with_format(None)[start:end]
    series = {}
    for key in keys:
        frames = [vector(frame) for frame in columns[key]]
        count = max(map(len, frames), default=0)
        names = features[key].get("names")
        if not isinstance(names, list) or len(names) != count or not all(isinstance(n, str) for n in names):
            names = [f"{key}[{i}]" for i in range(count)]
        for index, name in enumerate(names):
            series.setdefault(name, {})[key] = [
                frame[index] if index < len(frame) else float("nan") for frame in frames
            ]
    return series


class DatasetBrowser(ttk.Frame):
    def __init__(self, parent, default_dir, use_for_training, use_for_inference, *, project_dir):
        super().__init__(parent, padding=10)
        self.default_dir = default_dir
        self.use_for_training = use_for_training
        self.use_for_inference = use_for_inference
        self.reader = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dataset-preview")
        self.future = None
        self.plot_future = self.plot_request = self.plot_loaded = None
        self.displayed_query = None
        self.plot_visible = False
        self.dataset = self.root = self.photo = None
        self.episodes = {}
        self.last_query = None
        self.playing = False
        self.path = tk.StringVar(value="选择包含 meta/info.json 的数据集目录")
        self.summary = tk.StringVar(value="")
        self.task = tk.StringVar(value="")
        self.position = tk.StringVar(value="")
        self.camera_detail = tk.StringVar(value="")
        self.vector_detail = tk.StringVar(value="")
        self.frame = tk.DoubleVar(value=0)

        top = ttk.Frame(self)
        top.pack(fill="x")
        self.open_button = ttk.Button(top, text="选择数据集", command=self.choose)
        self.open_button.pack(side="left")
        self.simulation_button = ttk.Button(top, text="选择仿真数据目录",
                                            command=lambda: self.choose(project_dir))
        self.simulation_button.pack(side="left", padx=(6, 0))
        ttk.Label(self, textvariable=self.path, wraplength=735).pack(anchor="w", pady=(4, 0))
        ttk.Label(self, textvariable=self.summary, wraplength=735).pack(anchor="w", pady=(4, 2))

        controls = ttk.Frame(self)
        controls.pack(fill="x")
        ttk.Label(controls, text="回合").pack(side="left")
        self.episode = ttk.Combobox(controls, width=7, state="readonly")
        self.episode.pack(side="left", padx=(4, 12))
        self.episode.bind("<<ComboboxSelected>>", self.episode_changed)
        ttk.Label(controls, text="相机").pack(side="left")
        self.camera = ttk.Combobox(controls, width=14, state="readonly")
        self.camera.pack(side="left", padx=(4, 12))
        self.play_button = ttk.Button(controls, text="播放", command=self.toggle_play, state="disabled")
        self.play_button.pack(side="left")
        self.train_button = ttk.Button(controls, text="用于训练", command=self.select_training, state="disabled")
        self.train_button.pack(side="right")
        self.prompt_button = ttk.Button(controls, text="将任务用于推理", command=self.select_prompt, state="disabled")
        self.prompt_button.pack(side="right", padx=6)

        seeker = ttk.Frame(self)
        seeker.pack(fill="x", pady=(5, 2))
        self.slider = ttk.Scale(seeker, from_=0, to=1, variable=self.frame, state="disabled")
        self.slider.pack(side="left", fill="x", expand=True)
        ttk.Label(seeker, textvariable=self.position, width=23, anchor="e").pack(side="right")
        ttk.Label(self, textvariable=self.task, wraplength=740).pack(anchor="w")
        content = ttk.Frame(self)
        content.pack(fill="x", pady=(4, 0))
        content.columnconfigure(0, weight=1)
        content.columnconfigure(1, weight=1)
        camera_panel = ttk.Frame(content)
        camera_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        ttk.Label(camera_panel, textvariable=self.camera_detail, wraplength=350).pack(fill="x")
        self.preview = ttk.Label(camera_panel, text="打开数据集后在这里预览相机画面", anchor="center")
        self.preview.pack(fill="x")

        details = ttk.LabelFrame(content, text="Joints / 状态与动作", padding=4)
        details.grid(row=0, column=1, sticky="nsew")
        detail_header = ttk.Frame(details)
        detail_header.pack(fill="x")
        ttk.Label(detail_header, textvariable=self.vector_detail).pack(side="left")
        self.plot_button = ttk.Button(detail_header, text="切换到曲线", command=self.toggle_plot, state="disabled")
        self.plot_button.pack(side="right")
        self.table = ttk.Frame(details)
        self.table.pack(fill="both", expand=True)
        self.joints = ttk.Treeview(self.table, columns=("name", "state", "action"), show="headings", height=8)
        for key, title, width in (("name", "关节 / 分量", 150),
                                  ("state", STATE, 114), ("action", ACTION, 76)):
            self.joints.heading(key, text=title)
            self.joints.column(key, width=width, minwidth=width, anchor="w" if key == "name" else "e")
        scrollbar = ttk.Scrollbar(self.table, orient="vertical", command=self.joints.yview)
        self.joints.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        self.joints.pack(side="left", fill="both", expand=True)
        self.plot = EpisodePlot(details, self.seek_frame)
        self.after_id = self.after(50, self.poll)

    def choose(self, initial=None):
        initial = initial or self.root or self.default_dir
        while not initial.is_dir() and initial != initial.parent:
            initial = initial.parent
        selected = filedialog.askdirectory(parent=self, initialdir=initial)
        if selected:
            self.load_path(Path(selected))

    def load_path(self, root):
        self.playing = False
        self.dataset = None
        self.plot_loaded = None
        self.plot_button.configure(state="disabled")
        self.plot.set_message("选择回合查看曲线")
        self.path.set(str(root))
        self.play_button.configure(text="播放")
        self.clear_frame_details()
        if not (root / "meta" / "info.json").is_file():
            self.summary.set("找不到 meta/info.json，请选择已保存的数据集根目录。")
            self.preview.configure(image="", text="")
            self.task.set("")
            self.position.set("")
            self.future = None
            self.open_button.configure(state="normal")
            self.simulation_button.configure(state="normal")
            for widget in (self.play_button, self.train_button, self.prompt_button, self.slider):
                widget.configure(state="disabled")
            return
        self.summary.set("正在读取数据集…")
        self.task.set("")
        self.position.set("")
        self.preview.configure(image="", text="正在读取…")
        self.open_button.configure(state="disabled")
        self.simulation_button.configure(state="disabled")
        for widget in (self.play_button, self.train_button, self.prompt_button, self.slider):
            widget.configure(state="disabled")
        self.future = self.reader.submit(open_dataset, root)
        self.root = root
        self.last_query = None

    def show_dataset(self, result):
        self.dataset, self.episodes, cameras, self.info = result
        self.episode.configure(values=tuple(self.episodes))
        self.episode.current(0)
        self.camera.configure(values=tuple(key.removeprefix("observation.images.") for key in cameras))
        self.camera_keys = cameras
        if cameras:
            self.camera.current(0)
        else:
            self.camera.set("")
        robot = self.info.get("robot_type") or "未知机械臂"
        self.summary.set(f"{robot} · {self.info['codebase_version']} · "
                         f"{len(self.episodes)} 回合 · {len(self.dataset)} 帧 · {self.dataset.fps} FPS")
        self.play_button.configure(state="normal")
        self.plot_button.configure(state="normal")
        if isinstance(self.dataset, LegacyDataset):
            self.summary.set(self.summary.get() + " · v2 仿真数据可预览，训练请使用 OMY Notebook")
        else:
            self.train_button.configure(state="normal")
        self.episode_changed()

    def clear_frame_details(self):
        self.displayed_query = None
        self.plot.set_frame(None)
        self.camera_detail.set("")
        self.vector_detail.set("")
        self.joints.delete(*self.joints.get_children())

    def show_frame(self, result, query):
        from PIL import ImageTk

        index, start, end, camera = query
        self.displayed_query = query
        if self.plot_loaded == (self.dataset, start, end):
            self.plot.set_frame(index - start)
        position = f"第 {index - start + 1} / {end - start} 帧"
        if result.timestamp is not None:
            position += f" · {result.timestamp:.2f} s"
        self.position.set(position)
        self.task.set(result.task)
        self.prompt_button.configure(state="normal" if result.task else "disabled")
        parts = []
        if camera:
            feature = self.info["features"][camera]
            parts.append(camera.removeprefix("observation.images."))
            if result.resolution:
                width, height = result.resolution
                parts.append(f"{width}×{height}")
            codec = (feature.get("info") or {}).get("video.codec")
            if codec:
                parts.append(codec)
        self.camera_detail.set(" · ".join(parts))
        if result.image is None:
            self.preview.configure(image="", text="该帧没有相机图像")
        else:
            self.photo = ImageTk.PhotoImage(result.image)
            self.preview.configure(image=self.photo, text="")
        self.vector_detail.set(f"状态 {len(result.state)} 维 · 动作 {len(result.action)} 维")
        self.joints.delete(*self.joints.get_children())
        for name, state, action in format_joints(result, self.info["features"]):
            self.joints.insert("", "end", values=(name, "—" if state is None else f"{state:.5g}",
                                               "—" if action is None else f"{action:.5g}"))

    def episode_changed(self, _event=None):
        if self.dataset is None:
            return
        start, end = self.episodes[self.episode.get()]
        self.slider.configure(to=max(1, end - start - 1),
                              state="normal" if end - start > 1 else "disabled")
        self.frame.set(0)
        if self.plot_visible:
            self.refresh_plot()

    def toggle_plot(self):
        self.plot_visible = not self.plot_visible
        if self.plot_visible:
            self.table.pack_forget()
            self.plot.pack(fill="both", expand=True)
            self.plot_button.configure(text="切换到表格")
            self.refresh_plot()
        else:
            self.plot.pack_forget()
            self.table.pack(fill="both", expand=True)
            self.plot_button.configure(text="切换到曲线")

    def seek_frame(self, index):
        if self.playing:
            self.toggle_play()
        self.frame.set(index)

    def refresh_plot(self):
        if self.dataset is None:
            return
        start, end = self.episodes[self.episode.get()]
        request = (self.dataset, start, end)
        if request == self.plot_loaded or request == self.plot_request:
            return
        if self.plot_future is not None:
            self.plot_future.cancel()
        self.plot_loaded = None
        self.plot.set_message("正在读取状态和动作…")
        self.plot_request = request
        self.plot_future = self.reader.submit(episode_signals, *request, self.info["features"])

    def show_plot_result(self):
        future, self.plot_future = self.plot_future, None
        dataset, start, end = self.plot_request
        self.plot_request = None
        if dataset is not self.dataset or (start, end) != self.episodes[self.episode.get()]:
            return
        self.plot_loaded = (dataset, start, end)
        try:
            self.plot.set_series(future.result())
            if self.displayed_query is not None and self.displayed_query[1:3] == (start, end):
                self.plot.set_frame(self.displayed_query[0] - start)
        except Exception as error:
            detail = str(error).splitlines()
            self.plot.set_message(detail[0] if detail else "无法读取曲线")

    def toggle_play(self):
        self.playing = not self.playing
        if self.playing and self.frame.get() >= self.slider.cget("to"):
            self.frame.set(0)
        self.play_button.configure(text="暂停" if self.playing else "播放")

    def select_training(self):
        if self.dataset is not None and not isinstance(self.dataset, LegacyDataset):
            self.use_for_training(self.root)

    def select_prompt(self):
        if self.task.get():
            self.use_for_inference(self.task.get())

    def poll(self):
        interval = 45
        if self.plot_future is not None and self.plot_future.done():
            self.show_plot_result()
        if self.future is not None and self.future.done():
            future, self.future = self.future, None
            try:
                result = future.result()
                if self.dataset is None:
                    self.show_dataset(result)
                else:
                    self.show_frame(result, self.last_query)
                    if self.playing:
                        frame = int(self.frame.get())
                        _, start, end, _ = self.last_query
                        if frame < end - start - 1:
                            interval = max(16, round(1000 / self.dataset.fps))
                            self.frame.set(frame + 1)
                        else:
                            self.toggle_play()
            except Exception as error:
                self.playing = False
                self.play_button.configure(text="播放")
                self.clear_frame_details()
                self.position.set("")
                self.task.set("")
                self.prompt_button.configure(state="disabled")
                detail = str(error).splitlines()
                self.preview.configure(image="", text=detail[0] if detail else type(error).__name__,
                                       wraplength=720)
                if self.dataset is None:
                    self.summary.set("无法打开数据集")
            finally:
                self.open_button.configure(state="normal")
                self.simulation_button.configure(state="normal")

        if self.dataset is not None and self.future is None:
            start, end = self.episodes[self.episode.get()]
            offset = min(round(self.frame.get()), end - start - 1)
            camera_index = self.camera.current()
            key = self.camera_keys[camera_index] if camera_index >= 0 else None
            query = (start + offset, start, end, key)
            if query != self.last_query:
                self.last_query = query
                self.future = self.reader.submit(decode_frame, self.dataset, query[0], key)
            elif self.playing:
                if offset < end - start - 1:
                    self.frame.set(offset + 1)
                else:
                    self.toggle_play()

        self.after_id = self.after(interval, self.poll)

    def close(self):
        self.after_cancel(self.after_id)
        self.reader.shutdown(wait=False, cancel_futures=True)
