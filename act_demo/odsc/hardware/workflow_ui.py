"""Windows desktop panel for SO-101 collection, training and inference."""

from collections import deque
import json
import os
from pathlib import Path
from queue import Empty, SimpleQueue
import re
import subprocess
import sys
from threading import Thread
import time
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

from .camera_preview import PREVIEW_PREFIX, CameraPreview
from .dataset_browser import DatasetBrowser
from .policy_settings import FIELDS, TRAIN_DEFAULTS, cli_overrides, parse_overrides
from .workflow_state import inspect_checkpoint, load_profile, save_profile
from ..smolvla_backbone import resolve_backbone
from ..simulation.tabletop_objects import HOUSEHOLD, ORIGINAL
from ..simulation.tabletop_recording import existing_info as tabletop_dataset_info

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "so101_runs"
PROFILES = WORK / "profiles"
SCRIPTS = ROOT / "lerobot" / "so101_scripts"
DEFAULT_ENV = ROOT / ".env-act"
sys.path.insert(0, str(SCRIPTS))
from _entry import smolvla_camera_map


class Workflow:
    def __init__(self, window, initial_tab=None, initial_policy=None):
        self.window = window
        window.title("SO-101 工作台")
        window.geometry("920x740")
        window.minsize(790, 680)
        window.protocol("WM_DELETE_WINDOW", self.close)
        self.process = None
        self.operation = ""
        self.messages = SimpleQueue()
        self.camera_frames = deque(maxlen=1)
        self.values = {}
        self.policy_settings = {}
        self.calibration = WORK / "calibration"
        self.status = tk.StringVar(value="就绪")
        self.next_model = None
        self.last_checkpoint = None
        self.profile_path = None

        panel = ttk.Frame(window, padding=16)
        panel.pack(fill="both", expand=True)
        ttk.Label(panel, text="SO-101 工作台", font=("Microsoft YaHei UI", 18, "bold")).pack(anchor="w")
        toolbar = ttk.Frame(panel)
        toolbar.pack(fill="x", pady=(6, 12))
        ttk.Button(toolbar, text="打开仿真", command=self.simulation).pack(side="left")
        ttk.Button(toolbar, text="打开本地数据目录", command=self.open_work).pack(side="left", padx=8)
        ttk.Button(toolbar, text="操作说明", command=lambda: os.startfile(ROOT / "docs" / "SO101_图形工作台.md")).pack(side="left")
        ttk.Button(toolbar, text="保存任务配置", command=self.save_task_profile).pack(side="right")
        ttk.Button(toolbar, text="载入任务配置", command=lambda: self.invoke(self.open_task_profile)).pack(side="right", padx=6)
        notebook = ttk.Notebook(panel)
        notebook.pack(fill="x")
        self.notebook = notebook
        devices, record, train, rollout = (ttk.Frame(notebook, padding=12) for _ in range(4))
        for tab, label in zip((devices, record, train, rollout), ("设备与标定", "采集数据", "模型训练", "真机推理")):
            notebook.add(tab, text=label)

        self.ports = [
            self.field(devices, 0, "从臂串口", "follower", choices=[]),
            self.field(devices, 1, "主臂串口", "leader", choices=[]),
        ]
        self.field(devices, 2, "俯视 / 正面相机编号", "top", "0")
        self.field(devices, 3, "手腕相机编号", "wrist", "1")
        self.field(devices, 4, "相机宽度 × 高度", "resolution", "640x480")
        self.field(devices, 5, "相机布局", "camera_layout", "俯视 + 手腕", choices=["俯视 + 手腕", "单个正面相机"])
        self.field(devices, 6, "采集帧率", "fps", "30")
        self.buttons(devices, 7, ("刷新串口", self.scan), ("标定从臂", lambda: self.invoke(self.calibrate, "follower")),
                     ("标定主臂", lambda: self.invoke(self.calibrate, "leader")))

        self.field(record, 0, "数据集名称", "name", "pick-place")
        self.field(record, 1, "任务描述", "task", "Pick the object and place it in the tray")
        self.field(record, 2, "录制轮数", "episodes", "10")
        self.field(record, 3, "每轮秒数", "episode_time", "15")
        self.field(record, 4, "回位准备秒数", "reset_time", "10")
        self.buttons(record, 5, ("开始采集", lambda: self.invoke(self.record)),
                     ("下一阶段", lambda: self.send("next")), ("放弃并重录", lambda: self.send("retry")))
        self.camera_preview = CameraPreview(record)
        self.camera_preview.grid(row=6, column=0, columnspan=3, sticky="ew", pady=(4, 0))

        self.field(train, 0, "数据集目录", "dataset", browse=True)
        self.field(train, 1, "训练步数", "steps", "1000")
        self.field(train, 2, "检查点保存间隔（步）", "save_freq", "100")
        ttk.Label(train, text="0 表示只在结束或暂停时保存").grid(row=2, column=2, padx=6, sticky="w")
        self.field(train, 3, "批大小", "batch", "2")
        self.field(train, 4, "训练设备", "train_device", "cpu", choices=["cpu", "cuda"])
        self.field(train, 5, "模型", "train_policy", initial_policy or "ACT", choices=["ACT", "SmolVLA"])
        self.field(train, 6, "训练输出目录", "output_dir")
        ttk.Button(train, text="选择上级目录", command=self.choose_training_output).grid(row=6, column=2, padx=6)
        ttk.Label(train, text="留空时保存到项目的 so101_runs/models。也可以填写新目录的完整路径。").grid(
            row=7, column=1, sticky="w")
        self.environment_field(train, 8, "train")
        self.field(train, 9, "数据加载进程数", "num_workers", "0")
        ttk.Label(train, text="0 使用主进程，2 可试跑并行加载").grid(row=9, column=2, padx=6, sticky="w")
        self.field(train, 10, "SmolVLM2 骨干目录", "smolvla_backbone", browse=True)
        self.buttons(train, 11, ("开始训练", lambda: self.invoke(self.train)),
                     ("模型参数", lambda: self.edit_policy("train")),
                     ("预览所选数据集", self.preview_training_dataset),
                     ("断点续训", lambda: self.invoke(self.resume_training)))

        self.field(rollout, 0, "模型目录", "model", browse=True)
        self.duration_field = self.field(rollout, 1, "运行秒数", "duration", "10")
        self.continuous_inference = tk.BooleanVar(value=False)
        ttk.Checkbutton(rollout, text="持续推理", variable=self.continuous_inference,
                        command=self.update_rollout_duration).grid(row=1, column=2, padx=6, sticky="w")
        self.field(rollout, 2, "推理设备", "infer_device", "cpu", choices=["cpu", "cuda"])
        self.field(rollout, 3, "模型", "infer_policy", initial_policy or "ACT", choices=["ACT", "SmolVLA"])
        self.field(rollout, 4, "任务文本", "infer_task")
        self.infer_task_help = tk.StringVar()
        ttk.Label(rollout, textvariable=self.infer_task_help, wraplength=590).grid(row=5, column=1, sticky="w")
        self.values["infer_policy"].trace_add("write", self.update_inference_task_help)
        self.update_inference_task_help()
        self.save_eval = tk.BooleanVar(value=True)
        self.save_eval_choice = self.save_eval.get()
        self.save_eval_button = ttk.Checkbutton(rollout, text="保存本轮评估数据", variable=self.save_eval)
        self.save_eval_button.grid(row=6, column=1, sticky="w")
        self.environment_field(rollout, 7, "infer")
        ttk.Label(rollout, text="SmolVLM2 骨干目录").grid(row=8, column=0, sticky="w", padx=(0, 12))
        ttk.Entry(rollout, textvariable=self.values["smolvla_backbone"]).grid(row=8, column=1, sticky="ew", pady=4)
        ttk.Button(rollout, text="选择目录", command=lambda: self.choose(self.values["smolvla_backbone"])).grid(
            row=8, column=2, padx=6)
        self.buttons(rollout, 9, ("启动真机推理", lambda: self.invoke(self.rollout)),
                     ("模型参数", lambda: self.edit_policy("infer")))
        self.dataset_browser = DatasetBrowser(notebook, WORK / "datasets",
                                              self.set_training_dataset, self.set_inference_task,
                                              project_dir=ROOT)
        notebook.add(self.dataset_browser, text="浏览数据集")
        self.tabs = {"calibrate": devices, "record": record, "train": train, "rollout": rollout}
        if initial_tab in self.tabs:
            notebook.select(self.tabs[initial_tab])

        runtime = ttk.Frame(panel)
        runtime.pack(fill="x", pady=(12, 6))
        ttk.Label(runtime, textvariable=self.status).pack(side="left")
        self.stop_button = ttk.Button(runtime, text="停止当前任务", command=lambda: self.send("stop"), state="disabled")
        self.stop_button.pack(side="right")
        ttk.Button(runtime, text="清空日志", command=self.clear_log).pack(side="right", padx=6)
        self.range_button = ttk.Button(runtime, text="完成范围标定", command=self.finish_range)
        self.progress_panel = ttk.Frame(panel)
        self.progress_value = tk.DoubleVar(value=0)
        self.progress_text = tk.StringVar(value="")
        ttk.Progressbar(self.progress_panel, mode="determinate", variable=self.progress_value).pack(fill="x")
        ttk.Label(self.progress_panel, textvariable=self.progress_text).pack(anchor="w")
        self.log = tk.Text(panel, wrap="word", height=12, state="disabled", font=("Consolas", 10))
        self.log.pack(fill="both", expand=True)
        self.scan()
        self.window.after(75, self.poll)

    def field(self, parent, row, label, name, default="", *, choices=None, browse=False):
        parent.columnconfigure(1, weight=1)
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 12), pady=4)
        value = self.values[name] = tk.StringVar(value=default)
        widget = (ttk.Combobox(parent, textvariable=value, values=choices)
                  if choices is not None else ttk.Entry(parent, textvariable=value))
        widget.grid(row=row, column=1, sticky="ew", pady=4)
        if browse:
            ttk.Button(parent, text="选择目录", command=lambda: self.choose(value)).grid(row=row, column=2, padx=6)
        return widget

    def buttons(self, parent, row, *buttons):
        frame = ttk.Frame(parent)
        frame.grid(row=row, column=1, sticky="w", pady=8)
        for label, action in buttons:
            ttk.Button(frame, text=label, command=action).pack(side="left", padx=(0, 6))

    def choose(self, variable):
        selected = filedialog.askdirectory(parent=self.window, initialdir=WORK if WORK.is_dir() else ROOT)
        if selected:
            variable.set(selected)

    def environment_field(self, parent, row, phase):
        self.field(parent, row, "Python 环境", f"{phase}_env", str(DEFAULT_ENV))
        ttk.Button(parent, text="选择环境", command=lambda: self.choose_environment(phase)).grid(
            row=row, column=2, padx=6)

    def choose_environment(self, phase):
        current = Path(self.get(f"{phase}_env"))
        initial = current if current.is_dir() else current.parent
        selected = filedialog.askdirectory(parent=self.window, initialdir=initial if initial.is_dir() else ROOT)
        if selected:
            self.values[f"{phase}_env"].set(selected)

    def selected_python(self, phase):
        value = self.get(f"{phase}_env")
        path = Path(value).expanduser().resolve() if value else DEFAULT_ENV
        candidates = [path / "Scripts" / "python.exe", path / "python.exe"] if path.is_dir() else [path]
        for candidate in candidates:
            if candidate.is_file() and candidate.name.lower() == "python.exe":
                return candidate
        raise ValueError(f"找不到 Python。请选择 venv、Conda 环境目录，或填写 python.exe 完整路径。\n{path}")

    def preview_training_dataset(self):
        self.notebook.select(self.dataset_browser)
        selected = self.get("dataset")
        if selected:
            self.dataset_browser.load_path(Path(selected))
        else:
            self.dataset_browser.choose()

    def set_training_dataset(self, directory):
        self.values["dataset"].set(str(directory))
        self.notebook.select(self.tabs["train"])

    def set_inference_task(self, task):
        self.values["infer_task"].set(task)
        self.notebook.select(self.tabs["rollout"])

    def update_inference_task_help(self, *_):
        if self.get("infer_policy").lower() == "smolvla":
            self.infer_task_help.set("SmolVLA 会读取这段指令。可从数据集带入，也可以直接修改。")
        else:
            self.infer_task_help.set("ACT 根据相机和关节状态预测动作。此文本用于标记保存的评估回合。")

    def update_rollout_duration(self):
        continuous = self.continuous_inference.get()
        state = "disabled" if continuous else "normal"
        self.duration_field.configure(state=state)
        self.save_eval_button.configure(state=state)
        if continuous:
            self.save_eval_choice = self.save_eval.get()
            self.save_eval.set(False)
        else:
            self.save_eval.set(self.save_eval_choice)

    def get(self, name):
        return self.values[name].get().strip()

    def number(self, name, minimum=1, maximum=None):
        value = int(self.get(name))
        if value < minimum or (maximum is not None and value > maximum):
            raise ValueError(f"{name} 的数值超出范围")
        return value

    def scan(self):
        try:
            from serial.tools.list_ports import comports
        except ImportError:
            self.status.set("串口组件尚未安装")
            return
        ports = sorted(item.device for item in comports())
        for widget in self.ports:
            widget.configure(values=ports)
        self.status.set("已检测到 " + "、".join(ports) if ports else "未检测到串口。仍可打开仿真或训练已有数据。")

    def invoke(self, action, *args):
        if self.process is not None:
            messagebox.showinfo("任务正在运行", "等当前任务结束后再开始下一步。", parent=self.window)
            return
        try:
            action(*args)
        except (OSError, ValueError, KeyError) as error:
            messagebox.showerror("检查设置", str(error), parent=self.window)

    def open_work(self):
        WORK.mkdir(exist_ok=True)
        os.startfile(WORK)

    def save_task_profile(self):
        try:
            PROFILES.mkdir(parents=True, exist_ok=True)
            current = self.profile_path
            selected = filedialog.asksaveasfilename(
                parent=self.window, title="保存任务配置", defaultextension=".json",
                filetypes=[("任务配置", "*.json")], initialdir=current.parent if current else PROFILES,
                initialfile=current.name if current else f"{self.get('name') or 'so101'}.json",
            )
            if not selected:
                return
            profile = {
                "version": 1,
                "fields": {name: value.get() for name, value in self.values.items()},
                "policy_settings": {"/".join(key): value for key, value in self.policy_settings.items()},
                "continuous": self.continuous_inference.get(),
                "save_eval": self.save_eval_choice if self.continuous_inference.get() else self.save_eval.get(),
                "scene_dir": str(getattr(self, "scene_dir", "")),
                "sim_checkpoint": str(getattr(self, "sim_checkpoint", "")),
            }
            self.profile_path = Path(selected)
            save_profile(self.profile_path, profile)
            self.append(f"任务配置已保存 {self.profile_path}\n")
        except (OSError, ValueError) as error:
            messagebox.showerror("保存任务配置", str(error), parent=self.window)

    def open_task_profile(self):
        current = self.profile_path
        selected = filedialog.askopenfilename(
            parent=self.window, title="载入任务配置", filetypes=[("任务配置", "*.json")],
            initialdir=current.parent if current else (PROFILES if PROFILES.is_dir() else WORK),
        )
        if not selected:
            return
        path = Path(selected)
        profile = load_profile(path)
        self.values["num_workers"].set(profile["fields"].get("num_workers", "0"))
        self.values["smolvla_backbone"].set(profile["fields"].get("smolvla_backbone", ""))
        for name, value in profile["fields"].items():
            if name in self.values:
                self.values[name].set(value)
        self.policy_settings = {
            key: profile.get("policy_settings", {})["/".join(key)]
            for key in FIELDS if "/".join(key) in profile.get("policy_settings", {})
        }
        self.save_eval_choice = profile.get("save_eval", True)
        self.save_eval.set(self.save_eval_choice)
        self.continuous_inference.set(profile.get("continuous", False))
        self.update_rollout_duration()
        base = ROOT / "act_demo" / "odsc"
        self.scene_dir = Path(profile.get("scene_dir") or base / "scene")
        self.sim_checkpoint = Path(profile.get("sim_checkpoint") or base / "checkpoint")
        self.profile_path = path
        self.append(f"任务配置已载入 {path}\n")

    def simulation(self):
        dialog = tk.Toplevel(self.window)
        dialog.title("打开仿真")
        dialog.transient(self.window)
        dialog.columnconfigure(1, weight=1)
        dialog.minsize(685, 210)
        names = {chinese: key for key, (chinese, _) in HOUSEHOLD.items()}
        names.update({f"{chinese}（原桌面）": key for key, (chinese, _) in ORIGINAL.items()})
        modes = ("键盘练习", "采集数据", "权重推理")
        object_name = tk.StringVar(dialog, value=next(iter(names)))
        mode = tk.StringVar(dialog, value=modes[0])
        path = tk.StringVar(dialog)
        task = tk.StringVar(dialog)
        device = tk.StringVar(dialog, value="cuda")
        backbone = self.values["smolvla_backbone"]
        for row, (label, variable, choices) in enumerate((
            ("桌面放盘目标", object_name, list(names)), ("桌面放盘模式", mode, modes),
        )):
            ttk.Label(dialog, text=label).grid(row=row, column=0, padx=8, pady=6, sticky="w")
            ttk.Combobox(dialog, textvariable=variable, values=choices, state="readonly").grid(
                row=row, column=1, padx=5, sticky="ew")
        path_label = ttk.Label(dialog)
        path_label.grid(row=2, column=0, padx=8, sticky="w")
        path_field = ttk.Entry(dialog, textvariable=path)
        path_field.grid(row=2, column=1, padx=5, pady=4, sticky="ew")
        ttk.Label(dialog, text="初始任务描述（可选）").grid(row=3, column=0, padx=8, sticky="w")
        ttk.Entry(dialog, textvariable=task).grid(row=3, column=1, padx=5, pady=4, sticky="ew")
        ttk.Label(dialog, text="仿真推理设备").grid(row=4, column=0, padx=8, pady=4, sticky="w")
        device_field = ttk.Combobox(dialog, textvariable=device, values=("cuda", "cpu"), width=12)
        device_field.grid(row=4, column=1, padx=5, sticky="w")
        ttk.Label(dialog, text="SmolVLM2 骨干目录").grid(row=5, column=0, padx=8, pady=4, sticky="w")
        backbone_field = ttk.Entry(dialog, textvariable=backbone)
        backbone_field.grid(row=5, column=1, padx=5, sticky="ew")
        ttk.Label(dialog, text="留空时使用项目的 so101_runs/base_models").grid(
            row=6, column=1, padx=5, sticky="w")

        def browse_backbone():
            initial = Path(backbone.get().strip() or WORK / "base_models")
            selected = filedialog.askdirectory(parent=dialog, initialdir=initial if initial.is_dir() else WORK,
                                               title="选择含骨干权重的目录")
            if selected:
                backbone.set(selected)

        backbone_button = ttk.Button(dialog, text="浏览", command=browse_backbone)
        backbone_button.grid(row=5, column=2, padx=8)
        def browse():
            selected = filedialog.askdirectory(parent=dialog, initialdir=WORK if WORK.is_dir() else ROOT,
                                               title="选择已有数据集或权重目录")
            if selected:
                path.set(selected)

        def new_dataset():
            selected = filedialog.askdirectory(parent=dialog, initialdir=WORK if WORK.is_dir() else ROOT,
                                               title="选择新数据集的上一级目录")
            if selected:
                directory = Path(selected) / f"tabletop-{time.strftime('%Y%m%d-%H%M%S')}"
                path.set(str(directory))

        path_button = ttk.Button(dialog, text="浏览", command=browse)
        path_button.grid(row=2, column=2, padx=8)
        new_button = ttk.Button(dialog, text="新建", command=new_dataset)
        new_button.grid(row=2, column=3, padx=(0, 8))

        def change_mode(*_):
            selected = mode.get()
            path.set(str(getattr(self, "tabletop_checkpoint", "")) if selected == "权重推理" else "")
            path_label.configure(text={"键盘练习": "目录", "采集数据": "数据集目录",
                                       "权重推理": "权重目录"}[selected])
            state = "disabled" if selected == modes[0] else "normal"
            path_field.configure(state=state)
            path_button.configure(state=state)
            device_field.configure(state="readonly" if selected == "权重推理" else "disabled")
            backbone_state = "normal" if selected == "权重推理" else "disabled"
            backbone_field.configure(state=backbone_state)
            backbone_button.configure(state=backbone_state)
            if selected == "采集数据":
                new_button.grid()
            else:
                new_button.grid_remove()

        def launch():
            args = ["--object", names[object_name.get()]]
            selected = mode.get()
            if selected != modes[0]:
                if not path.get().strip():
                    messagebox.showerror("选择目录", "请填写数据集或权重目录。", parent=dialog)
                    return
                directory = Path(path.get().strip()).expanduser().resolve()
                if selected == "采集数据":
                    try:
                        tabletop_dataset_info(directory)
                    except (OSError, ValueError) as exc:
                        messagebox.showerror("采集目录", str(exc), parent=dialog)
                        return
                if selected == "权重推理" and not (directory / "model.safetensors").is_file():
                    messagebox.showerror("权重目录", "请选择包含 model.safetensors 的目录。", parent=dialog)
                    return
                args += ["--record-dir" if selected == "采集数据" else "--checkpoint", str(directory)]
                if selected == "权重推理":
                    args += ["--device", device.get()]
                    if backbone.get().strip():
                        args += ["--backbone-dir", backbone.get().strip()]
            if task.get().strip():
                args += ["--task", task.get().strip()]
            try:
                process = subprocess.Popen(
                    [str(DEFAULT_ENV / "Scripts" / "python.exe"), "-u", "-m",
                     "act_demo.odsc.simulation.run_tabletop", *args], cwd=ROOT, stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                    env=dict(os.environ, PYTHONIOENCODING="utf-8"),
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
            except OSError as error:
                messagebox.showerror("启动仿真", str(error), parent=dialog)
                return

            def logs():
                for line in process.stdout:
                    self.messages.put(("line", line))
                if process.wait():
                    self.messages.put(("line", "桌面仿真已退出，请查看上方日志。\n"))

            Thread(target=logs, daemon=True).start()
            dialog.destroy()

        def open_odsc():
            dialog.destroy()
            self.odsc_simulation()

        mode.trace_add("write", change_mode)
        change_mode()
        ttk.Button(dialog, text="打开原 ODSC 分拣", command=open_odsc).grid(row=7, column=0, padx=8, pady=9)
        ttk.Button(dialog, text="启动桌面放盘", command=launch).grid(row=7, column=1, pady=9, sticky="e")
        dialog.grab_set()

    def odsc_simulation(self):
        dialog = tk.Toplevel(self.window)
        dialog.title("ODSC 分拣仿真")
        dialog.transient(self.window)
        dialog.columnconfigure(1, weight=1)
        dialog.minsize(650, 135)
        base = ROOT / "act_demo" / "odsc"
        scene = tk.StringVar(dialog, value=str(getattr(self, "scene_dir", base / "scene")))
        checkpoint = tk.StringVar(dialog, value=str(getattr(self, "sim_checkpoint", base / "checkpoint")))

        def browse(variable):
            current = Path(variable.get())
            selected = filedialog.askdirectory(parent=dialog, initialdir=current if current.is_dir() else ROOT)
            if selected:
                variable.set(selected)

        for row, (label, value) in enumerate((("ODSC 场景目录", scene), ("ACT 权重目录", checkpoint))):
            ttk.Label(dialog, text=label).grid(row=row, column=0, padx=8, pady=6, sticky="w")
            ttk.Entry(dialog, textvariable=value).grid(row=row, column=1, sticky="ew")
            ttk.Button(dialog, text="浏览", command=lambda item=value: browse(item)).grid(row=row, column=2, padx=8)

        def launch():
            scene_dir = Path(scene.get()).expanduser().resolve()
            model_dir = Path(checkpoint.get()).expanduser().resolve()
            if not (scene_dir / "assets" / "scene.xml").is_file():
                messagebox.showerror("场景目录", "请选择含 assets/scene.xml 的 ODSC 场景目录。", parent=dialog)
                return
            if not all((model_dir / name).is_file() for name in ("config.json", "model.safetensors",
                                                                "policy_preprocessor.json", "policy_postprocessor.json")):
                messagebox.showerror("权重目录", "请选择含模型配置、权重和前后处理器的目录。", parent=dialog)
                return
            try:
                subprocess.Popen(
                    [sys.executable, "-m", "act_demo.odsc.simulation.run_sim",
                     "--scene-dir", str(scene_dir), "--checkpoint", str(model_dir)],
                    cwd=ROOT,
                )
            except OSError as error:
                messagebox.showerror("启动仿真", str(error), parent=dialog)
                return
            self.scene_dir = scene_dir
            self.sim_checkpoint = model_dir
            dialog.destroy()

        ttk.Button(dialog, text="启动仿真", command=launch).grid(row=2, column=1, sticky="e", pady=10)
        dialog.grab_set()

    def arm(self, side):
        prefix = "robot" if side == "follower" else "teleop"
        port = self.get(side).upper()
        if not re.fullmatch(r"COM[1-9]\d*", port):
            raise ValueError("请先选择有效的主臂或从臂 COM 串口。")
        return [f"--{prefix}.type=so101_{side}", f"--{prefix}.port={port}",
                f"--{prefix}.id={side}_{port.lower()}",
                f"--{prefix}.calibration_dir={self.calibration / side}"]

    def cameras(self):
        width, height = map(int, self.get("resolution").lower().split("x"))
        if width <= 0 or height <= 0:
            raise ValueError("相机分辨率应为正数，例如 640x480。")
        if self.get("camera_layout") == "单个正面相机":
            indexes = {"front": self.number("top", 0)}
        else:
            indexes = {name: self.number(name, 0) for name in ("top", "wrist")}
            if indexes["top"] == indexes["wrist"]:
                raise ValueError("俯视与手腕相机需要分开的编号。")
        config = {name: dict(type="opencv", index_or_path=index, width=width, height=height,
                             fps=self.number("fps", 1, 60))
                  for name, index in indexes.items()}
        return f"--robot.cameras={json.dumps(config)}"

    def calibrate(self, side):
        self.start("calibrate", self.arm(side))

    def record(self):
        name, task = self.get("name"), self.get("task")
        arms = self.arm("follower") + self.arm("leader")
        if self.get("follower").upper() == self.get("leader").upper():
            raise ValueError("主臂和从臂要使用不同串口。")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,59}", name) or not task:
            raise ValueError("任务描述不能为空，数据集名称用字母、数字、短横线或下划线。")
        target = WORK / "datasets" / name
        if target.exists():
            raise ValueError(f"数据集目录已存在，请换一个名称。\n{target}")
        arguments = [*arms, self.cameras(), "--robot.max_relative_target=5", "--robot.use_degrees=true",
                     f"--dataset.repo_id=local/{name}", f"--dataset.root={target}",
                     f"--dataset.single_task={task}", f"--dataset.num_episodes={self.number('episodes')}",
                     f"--dataset.episode_time_s={self.number('episode_time')}",
                     f"--dataset.reset_time_s={self.number('reset_time', 0)}",
                     f"--dataset.fps={self.number('fps', 1, 60)}",
                     "--dataset.no_stamp=true", "--dataset.push_to_hub=false", "--dataset.video=false"]
        if messagebox.askokcancel("开始采集", "从臂会随主臂运动。确认工作区已清空。", parent=self.window):
            self.start("record", arguments)
            self.values["dataset"].set(str(target))
            if not self.get("infer_task"):
                self.values["infer_task"].set(task)

    def train(self):
        directory = self.folder("dataset", "meta/info.json")
        info = json.loads((directory / "meta/info.json").read_text(encoding="utf-8"))
        version = info.get("codebase_version", "")
        if info.get("robot_type") == "omy":
            raise ValueError("这是 OMY 数据。请使用 tutorials/omy 下的训练 Notebook。")
        if not version.startswith("v3."):
            raise ValueError(f"当前训练入口读取 LeRobot v3 数据。{version or '未知版本'} 可先在浏览页检查。")
        if info["total_episodes"] < 1:
            raise ValueError("这个数据集还没有已保存的回合。")
        steps = self.number("steps")
        save_freq = self.number("save_freq", minimum=0)
        num_workers = self.number("num_workers", minimum=0)
        policy = self.model_type("train")
        selected = self.get("output_dir")
        target = Path(selected).expanduser().resolve() if selected else self.suggest_training_output(WORK / "models")
        if target.exists():
            raise ValueError(f"训练输出目录已存在，请选一个新目录。\n{target}")
        overrides = self.policy_arguments("train", policy, TRAIN_DEFAULTS[policy])
        self.append(f"训练输出目录 {target}\n")
        self.start("train", [f"--dataset.repo_id=local/{directory.name}", f"--dataset.root={directory}",
                             "--dataset.video_backend=pyav",
                             f"--policy.device={self.get('train_device')}", "--policy.push_to_hub=false",
                             "--wandb.enable=false", f"--num_workers={num_workers}", f"--steps={steps}",
                             f"--batch_size={self.number('batch')}", f"--output_dir={target}",
                             "--save_checkpoint=true", f"--save_freq={save_freq}",
                             f"--log_freq={min(steps, 20)}",
                             *overrides], policy)
        self.next_model = target

    def resume_training(self):
        save_freq = self.number("save_freq", minimum=0)
        num_workers = self.number("num_workers", minimum=0)
        initial = self.last_checkpoint or WORK / "models"
        chosen = filedialog.askdirectory(parent=self.window, title="选择训练输出或检查点目录",
                                         initialdir=initial if initial.is_dir() else WORK)
        if not chosen:
            return
        config_file, step, config = inspect_checkpoint(Path(chosen))
        saved_dataset = config["dataset"]
        source = Path(saved_dataset.get("root") or "")
        if not saved_dataset.get("root") or not (source / "meta" / "info.json").is_file():
            raise ValueError(f"检查点的数据集目录不可用，请先恢复原数据位置。\n{source}")
        total = simpledialog.askinteger("断点续训", f"已保存第 {step} 步。请输入续训后的总步数。",
                                       minvalue=step + 1, initialvalue=max(step + 1, config["steps"]),
                                       parent=self.window)
        if total is None:
            return
        selected = self.get("output_dir")
        target = Path(selected).expanduser().resolve() if selected else None
        if target is None or target.exists():
            previous_run = config_file.parents[3]
            parent = target.parent if target is not None else previous_run.parent
            target = parent / f"{previous_run.name}-resume-{os.urandom(3).hex()}"
        policy = config["policy"]["type"]
        self.start("train", [f"--config_path={config_file}", "--resume=true", f"--steps={total}",
                             f"--output_dir={target}", "--save_checkpoint=true", f"--num_workers={num_workers}",
                             f"--save_freq={save_freq}", f"--log_freq={min(total - step, 20)}",
                             f"--policy.device={self.get('train_device')}", "--policy.push_to_hub=false",
                             "--wandb.enable=false"], policy)
        self.values["dataset"].set(str(source))
        self.values["steps"].set(str(total))
        self.values["train_policy"].set("ACT" if policy == "act" else "SmolVLA")
        self.values["output_dir"].set(str(target))
        self.progress_value.set(100 * step / total)
        self.progress_text.set(f"从第 {step} 步恢复 · 目标 {total} 步")
        self.next_model = target
        self.append(f"续训检查点 {config_file.parent}\n训练输出目录 {target}\n")

    def suggest_training_output(self, parent):
        dataset_name = Path(self.get("dataset")).name or "so101"
        return parent / f"{self.model_type('train')}-{dataset_name}-{os.urandom(4).hex()}"

    def choose_training_output(self):
        parent = filedialog.askdirectory(parent=self.window, initialdir=WORK if WORK.is_dir() else ROOT)
        if parent:
            self.values["output_dir"].set(str(self.suggest_training_output(Path(parent).resolve())))

    def model_type(self, phase):
        policy = self.get(f"{phase}_policy").lower()
        if policy not in ("act", "smolvla"):
            raise ValueError("请选择 ACT 或 SmolVLA。")
        return policy

    def checkpoint_defaults(self, phase, policy):
        if phase == "train":
            return TRAIN_DEFAULTS[policy]
        model = self.get("model")
        config_path = Path(model).expanduser() / "config.json"
        if model and config_path.is_file():
            config = json.loads(config_path.read_text(encoding="utf-8"))
            if config.get("type") == policy:
                return config
        return {}

    def edit_policy(self, phase):
        try:
            policy = self.model_type(phase)
            defaults = self.checkpoint_defaults(phase, policy)
        except (ValueError, OSError) as error:
            messagebox.showerror("模型参数", str(error), parent=self.window)
            return
        dialog = tk.Toplevel(self.window)
        dialog.title(f"{'ACT' if policy == 'act' else 'SmolVLA'} {'训练' if phase == 'train' else '推理'}参数")
        dialog.transient(self.window)
        dialog.columnconfigure(1, weight=1)
        dialog.minsize(520, 130)
        ttk.Label(dialog, text="留空沿用训练默认值或权重配置。", padding=8).grid(row=0, columnspan=3, sticky="w")
        values = {}
        saved = self.policy_settings.get((phase, policy), {})
        for row, (name, label, kind) in enumerate(FIELDS[phase, policy], 1):
            ttk.Label(dialog, text=f"{label}\n{name}").grid(row=row, column=0, padx=8, pady=4, sticky="w")
            values[name] = value = tk.StringVar(dialog, value=saved.get(name, ""))
            if kind[0] in (int, float):
                widget = ttk.Entry(dialog, textvariable=value)
            else:
                widget = ttk.Combobox(dialog, textvariable=value, values=("", *kind), state="readonly")
            widget.grid(row=row, column=1, sticky="ew")
            default = defaults.get(name)
            shown = json.dumps(default) if default is not None else "—"
            ttk.Label(dialog, text=shown).grid(row=row, column=2, padx=8, sticky="w")

        def apply():
            inputs = {name: value.get() for name, value in values.items()}
            try:
                parse_overrides(phase, policy, inputs, defaults)
            except ValueError as error:
                messagebox.showerror("检查参数", str(error), parent=dialog)
                return
            self.policy_settings[phase, policy] = inputs
            dialog.destroy()

        controls = ttk.Frame(dialog, padding=8)
        controls.grid(row=len(values) + 1, columnspan=3, sticky="e")
        ttk.Button(controls, text="清空修改", command=lambda: [value.set("") for value in values.values()]).pack(side="left")
        ttk.Button(controls, text="应用", command=apply).pack(side="left", padx=6)
        ttk.Button(controls, text="取消", command=dialog.destroy).pack(side="left")
        dialog.grab_set()

    def policy_arguments(self, phase, policy, defaults):
        values = self.policy_settings.get((phase, policy), {})
        return cli_overrides(parse_overrides(phase, policy, values, defaults))

    def folder(self, key, required):
        directory = Path(self.get(key))
        if not self.get(key) or not (directory / required).is_file():
            raise ValueError(f"请选一个包含 {required} 的目录。")
        return directory.resolve()

    def rollout(self):
        model = self.folder("model", "model.safetensors")
        if self.is_tabletop_checkpoint(model):
            raise ValueError("请选择「打开仿真 → 权重推理」运行桌面抓放权重。")
        if model == (ROOT / "act_demo" / "odsc" / "checkpoint").resolve():
            raise ValueError("ODSC 权重用于仿真。请选择用真机数据训练的权重。")
        config = json.loads((model / "config.json").read_text(encoding="utf-8"))
        features = config.get("input_features", {})
        rgb_args = self.cameras()
        cameras = json.loads(rgb_args.split("=", 1)[1])
        policy = self.model_type("infer")
        camera_keys = [f"observation.images.{name}" for name in cameras]
        rename_map = smolvla_camera_map(camera_keys) if policy == "smolvla" else {}
        expected = {"observation.state", *(rename_map.get(key, key) for key in camera_keys)}
        if config.get("type") != policy or set(features) != expected:
            raise ValueError("请选择与模型类型、相机布局匹配的真机权重。")
        if config.get("repo_id") == "pepijn223/odsc-so101-act":
            raise ValueError("ODSC 权重用于仿真。请选择用真机数据训练的权重。")
        for name, camera in cameras.items():
            key = f"observation.images.{name}"
            if features[rename_map.get(key, key)]["shape"] != [3, camera["height"], camera["width"]]:
                raise ValueError(f"{name} 相机分辨率与训练配置不一致。")
        continuous = self.continuous_inference.get()
        duration = 0 if continuous else self.number("duration", 1, 60)
        fps = self.number("fps", 1, 60)
        task = self.get("infer_task")
        save_eval = self.save_eval.get() and not continuous
        if not task and policy == "smolvla":
            raise ValueError("请填写 SmolVLA 的任务指令，也可以从数据集浏览页带入。")
        if not task and save_eval:
            raise ValueError("请填写 ACT 评估标签，也可以取消「保存本轮评估数据」。")
        arguments = [*self.arm("follower"), rgb_args, "--robot.max_relative_target=5", "--robot.use_degrees=true",
                     f"--policy.path={model}", f"--policy.device={self.get('infer_device')}",
                     f"--fps={fps}", f"--duration={duration}", f"--task={task}"]
        arguments += self.policy_arguments("infer", policy, config)
        if rename_map:
            arguments.append("--rename_map=" + json.dumps(rename_map))
        if save_eval:
            name = f"eval_{os.urandom(6).hex()}"
            arguments += ["--strategy.type=episodic", "--strategy.reset_to_initial_position=false",
                          f"--dataset.repo_id=local/{name}", f"--dataset.root={WORK / 'evaluations' / name}",
                          f"--dataset.single_task={task}", f"--dataset.fps={fps}",
                          "--dataset.num_episodes=1", f"--dataset.episode_time_s={duration}",
                          "--dataset.reset_time_s=0", "--dataset.no_stamp=true",
                          "--dataset.push_to_hub=false", "--dataset.video=false"]
        else:
            arguments += ["--strategy.type=base"]
        if continuous:
            prompt = "机械臂将持续自主运行。点「停止当前任务」结束。请确认可立即切断电机电源。"
        else:
            prompt = f"机械臂将自主运行最多 {duration} 秒。请确认可立即切断电机电源。"
        if task and (policy == "smolvla" or save_eval):
            label = "SmolVLA 指令" if policy == "smolvla" else "ACT 评估标签"
            prompt += f"\n\n{label}\n{task}"
        if messagebox.askokcancel("启动真机推理", prompt,
                                  parent=self.window):
            self.start("rollout", arguments, policy)

    def start(self, operation, arguments, policy=None):
        if policy == "smolvla" and operation in ("train", "rollout"):
            backbone = resolve_backbone(self.get("smolvla_backbone"))
            arguments = [*arguments, f"--policy.vlm_model_name={backbone}"]
        WORK.mkdir(exist_ok=True)
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", PYTHONNOUSERSITE="1")
        env["TORCH_HOME"] = str(WORK / "cache" / "torch")
        env.pop("PYTHONPATH", None)
        python = sys.executable
        phase = {"train": "train", "rollout": "infer"}.get(operation)
        if phase:
            python = str(self.selected_python(phase))
            prefix = Path(python).parent
            if prefix.name.lower() == "scripts":
                prefix = prefix.parent
            for key in ("PYTHONHOME", "VIRTUAL_ENV", "CONDA_PREFIX"):
                env.pop(key, None)
            if (prefix / "conda-meta").is_dir():
                env["CONDA_PREFIX"] = str(prefix)
                dll_paths = [prefix, prefix / "Library" / "bin", prefix / "Scripts"]
                env["PATH"] = os.pathsep.join([*(str(path) for path in dll_paths), env.get("PATH", "")])
            elif (prefix / "pyvenv.cfg").is_file():
                env["VIRTUAL_ENV"] = str(prefix)
            self.append(f"Python 环境 {python}\n")
        scripts = {"record": "record", "calibrate": "calibrate",
                   "train": f"train_{policy}", "rollout": f"infer_{policy}"}
        script = SCRIPTS / f"{scripts[operation]}.py"
        self.process = subprocess.Popen(
            [python, "-u", str(script), "--desktop-worker", *arguments], cwd=ROOT, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.PIPE, text=True,
            encoding="utf-8", errors="replace", creationflags=subprocess.CREATE_NO_WINDOW,
        )
        self.operation = operation
        if operation == "record":
            self.camera_frames.clear()
            self.camera_preview.begin()
        if operation == "train":
            self.last_checkpoint = None
            self.progress_value.set(0)
            self.progress_text.set("正在准备训练…")
            self.progress_panel.pack(fill="x", before=self.log, pady=(0, 6))
        else:
            self.progress_panel.pack_forget()
        self.status.set({"record": "正在采集", "train": "正在训练", "rollout": "正在推理",
                         "calibrate": "正在标定"}[operation])
        self.stop_button.configure(state="normal")
        Thread(target=self.read_output, args=(self.process,), daemon=True).start()

    def read_output(self, process):
        for line in process.stdout:
            if line.startswith(PREVIEW_PREFIX):
                self.camera_frames.append(line.removeprefix(PREVIEW_PREFIX))
            else:
                self.messages.put(("line", line))
        self.messages.put(("exit", process.wait()))

    def send(self, command):
        if self.process is None or (command in ("next", "retry") and self.operation != "record"):
            return
        try:
            self.process.stdin.write(command + "\n")
            self.process.stdin.flush()
            if command == "stop":
                self.status.set("正在等待当前训练步结束并保存检查点" if self.operation == "train"
                                else "正在停止，请等设备断开或数据保存完成")
        except OSError:
            pass

    def append(self, text):
        self.log.configure(state="normal")
        self.log.insert("end", text)
        self.log.see("end")
        self.log.configure(state="disabled")

    def clear_log(self):
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")

    def finish_range(self):
        self.send("range-done")
        self.range_button.pack_forget()

    def show_training_progress(self, progress):
        step, total = progress["step"], progress["total"]
        seconds = progress["seconds_per_step"]
        parts = [f"第 {step} / {total} 步"]
        self.progress_value.set(100 * step / max(1, total))
        if seconds:
            left = round((total - step) * seconds)
            minutes, remainder = divmod(left, 60)
            parts += [f"{seconds:.2f} 秒/步", f"预计剩余 {minutes} 分 {remainder} 秒"]
        if progress["memory"] is not None:
            parts.append(f"显存峰值 {progress['memory']:.2f} GiB")
        if progress["saving"]:
            parts.append("正在保存检查点")
        self.progress_text.set(" · ".join(parts))

    def poll(self):
        try:
            frame = self.camera_frames.popleft()
        except IndexError:
            pass
        else:
            if self.operation == "record" and self.process is not None:
                self.camera_preview.show(frame)
        try:
            for _ in range(100):
                kind, value = self.messages.get_nowait()
                if kind == "line" and value.startswith("@prompt "):
                    prompt = value.removeprefix("@prompt ").strip()
                    if "type 'c'" in prompt:
                        answer = messagebox.askyesnocancel("标定", "要重新标定吗？选择「否」使用原标定。",
                                                            parent=self.window)
                        self.send({True: "recalibrate", False: "continue", None: "stop"}[answer])
                    else:
                        answer = messagebox.askokcancel("设备操作", prompt, parent=self.window)
                        self.send("continue" if answer else "stop")
                elif kind == "line" and value.startswith("@range "):
                    self.append(value.removeprefix("@range "))
                    self.range_button.pack(side="right", padx=6)
                elif kind == "line" and value.startswith("@train_progress "):
                    self.show_training_progress(json.loads(value.removeprefix("@train_progress ")))
                elif kind == "line" and value.startswith("@train_checkpoint "):
                    self.last_checkpoint = Path(value.removeprefix("@train_checkpoint ").strip())
                    self.progress_text.set(self.progress_text.get().replace("正在保存检查点", "检查点已保存"))
                elif kind == "line":
                    self.append(value)
                else:
                    self.process = None
                    if self.operation == "record":
                        self.camera_frames.clear()
                        self.camera_preview.end()
                    self.range_button.pack_forget()
                    self.stop_button.configure(state="disabled")
                    self.status.set("已完成" if value == 0 else f"任务已结束（退出码 {value}），见下方日志")
                    if self.operation == "train" and value in (0, 130) and self.next_model:
                        checkpoints = sorted((self.next_model / "checkpoints").glob("[0-9]*/pretrained_model"),
                                             key=lambda model: int(model.parent.name)
                                             if model.parent.name.isdigit() else -1)
                        if checkpoints:
                            self.last_checkpoint = checkpoints[-1].parent
                            model = checkpoints[-1]
                            if self.is_tabletop_checkpoint(model):
                                self.tabletop_checkpoint = model
                                self.append(f"桌面仿真权重 {model}\n")
                            else:
                                self.values["model"].set(str(model))
                                config = json.loads((model / "config.json").read_text(encoding="utf-8"))
                                self.values["infer_policy"].set("SmolVLA" if config["type"] == "smolvla" else "ACT")
                            if value == 130:
                                self.status.set("训练已暂停，检查点已保存")
                    self.next_model = None
        except Empty:
            pass
        self.window.after(75, self.poll)

    @staticmethod
    def is_tabletop_checkpoint(model):
        try:
            config = json.loads((model / "train_config.json").read_text(encoding="utf-8"))
            dataset = Path(config["dataset"]["root"])
            info = json.loads((dataset / "meta" / "info.json").read_text(encoding="utf-8"))
            return info.get("robot_type") == "so101_tabletop"
        except (OSError, ValueError, KeyError, TypeError):
            return False

    def close(self):
        if self.process is not None:
            self.send("stop")
        else:
            self.dataset_browser.close()
            self.window.destroy()


def main(initial_tab=None, initial_policy=None):
    window = tk.Tk()
    policy_label = {"act": "ACT", "smolvla": "SmolVLA"}.get(initial_policy)
    Workflow(window, initial_tab, policy_label)
    window.mainloop()


if __name__ == "__main__":
    main()
