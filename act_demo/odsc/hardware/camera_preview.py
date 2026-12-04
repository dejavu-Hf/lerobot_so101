"""Low-rate previews of frames received by the recorder."""

import base64
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
import time
import tkinter as tk
from tkinter import ttk


PREVIEW_PREFIX = "@camera_preview "


class PreviewPublisher:
    def __init__(self):
        self.encoder = ThreadPoolExecutor(max_workers=1, thread_name_prefix="camera-preview")
        self.pending = None
        self.last_frame = float("-inf")

    def capture(self, observation, cameras, recording):
        now = time.monotonic()
        if now - self.last_frame < 0.2 or (self.pending is not None and not self.pending.done()):
            return
        frames = {}
        for name in cameras:
            pixels = observation.get(name)
            if getattr(pixels, "ndim", 0) == 3 and getattr(pixels, "dtype", None) == "uint8":
                frames[name] = pixels.copy()
        if frames:
            self.last_frame = now
            self.pending = self.encoder.submit(self.publish, frames, recording)

    @staticmethod
    def publish(frames, recording):
        from PIL import Image

        packet = {}
        for name, pixels in frames.items():
            try:
                image = Image.fromarray(pixels)
                width, height = image.size
                image.thumbnail((225, 120))
                encoded = BytesIO()
                image.convert("RGB").save(encoded, format="JPEG", quality=75)
                packet[name] = dict(width=width, height=height,
                                    image=base64.b64encode(encoded.getvalue()).decode("ascii"))
            except (OSError, TypeError, ValueError):
                continue
        if packet:
            print(PREVIEW_PREFIX + json.dumps({"recording": recording, "cameras": packet}), flush=True)

    def close(self):
        self.encoder.shutdown(wait=True)


class CameraPreview(ttk.LabelFrame):
    def __init__(self, parent):
        super().__init__(parent, text="实时相机预览", padding=6)
        self.status = tk.StringVar(self, value="开始采集后显示画面")
        ttk.Label(self, textvariable=self.status).pack(anchor="w")
        self.views = ttk.Frame(self)
        self.views.pack(fill="x")
        self.tiles = {}

    def begin(self):
        for child in self.views.winfo_children():
            child.destroy()
        self.tiles.clear()
        self.status.set("等待采集程序连接相机…")

    def show(self, raw):
        from PIL import Image, ImageTk

        try:
            packet = json.loads(raw)
            for name, frame in packet["cameras"].items():
                if name not in self.tiles:
                    tile = ttk.Frame(self.views)
                    tile.pack(side="left", padx=(0, 10), anchor="n")
                    ttk.Label(tile, text=f"{name}  ·  {frame['width']}×{frame['height']}").pack(anchor="w")
                    self.tiles[name] = ttk.Label(tile)
                    self.tiles[name].pack()
                with Image.open(BytesIO(base64.b64decode(frame["image"], validate=True))) as image:
                    photo = ImageTk.PhotoImage(image, master=self)
                label = self.tiles[name]
                label.configure(image=photo)
                label.image = photo
            self.status.set("正在采集" if packet["recording"] else "回位准备")
        except (OSError, ValueError, TypeError, KeyError):
            self.status.set("预览帧无法读取")

    def end(self):
        self.status.set("采集已结束")
