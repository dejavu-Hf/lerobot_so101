"""Episode signal plotting for the desktop dataset browser."""

from math import isfinite
import tkinter as tk
from tkinter import ttk


class EpisodePlot(ttk.Frame):
    def __init__(self, parent, seek):
        super().__init__(parent)
        self.seek = seek
        self.series = {}
        self.frame_index = None
        self.bounds = None
        self.message = "选择回合查看曲线"
        self.selection = ttk.Combobox(self, state="readonly")
        self.selection.pack(fill="x")
        self.selection.bind("<<ComboboxSelected>>", self.draw)
        self.canvas = tk.Canvas(self, width=345, height=174, background="white", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self.draw)
        self.canvas.bind("<Button-1>", self.seek_at)
        self.canvas.bind("<B1-Motion>", self.seek_at)

    def set_message(self, message):
        self.series = {}
        self.selection.configure(values=())
        self.selection.set("")
        self.message = message
        self.set_frame(None)
        self.draw()

    def set_series(self, series):
        previous = self.selection.get()
        self.series = series
        names = list(series)
        self.selection.configure(values=names)
        self.selection.set(previous if previous in series else names[0] if names else "")
        self.message = "当前回合没有可绘制的状态或动作"
        self.draw()

    def draw(self, _event=None):
        canvas = self.canvas
        canvas.delete("all")
        self.bounds = None
        width, height = canvas.winfo_width(), canvas.winfo_height()
        curves = self.series.get(self.selection.get(), {})
        valid = [value for values in curves.values() for value in values if isfinite(value)]
        if not valid or width < 100 or height < 85:
            message = "当前分量没有有效数值" if curves else self.message
            canvas.create_text(width / 2, height / 2, text=message, fill="#536579")
            return
        colors = {"observation.state": "#2466b3", "action": "#bb5423"}
        left, right, top, bottom = 58, width - 12, 28, height - 26
        count = max(map(len, curves.values()))
        low, high = min(valid), max(valid)
        padding = (high - low) * 0.08 if high > low else max(abs(low) * 0.05, 0.01)
        low, high = low - padding, high + padding
        self.bounds = left, right, top, bottom, count

        for tick in range(4):
            ratio = tick / 3
            y = bottom - ratio * (bottom - top)
            canvas.create_line(left, y, right, y, fill="#e3e9ef")
            canvas.create_text(left - 5, y, text=f"{low + ratio * (high - low):.3g}", anchor="e")
        canvas.create_line(left, top, left, bottom, right, bottom, fill="#8796a7")
        canvas.create_text(left, bottom + 12, text="1", anchor="w")
        canvas.create_text(right, bottom + 12, text=f"{count} 帧", anchor="e")

        for legend, (key, values) in enumerate(curves.items()):
            color = colors[key]
            canvas.create_text(left + legend * 122, 11, text=key, fill=color, anchor="w")
            points = []
            for index, value in enumerate(values):
                if isfinite(value):
                    x = left + index * (right - left) / max(1, count - 1)
                    y = bottom - (value - low) * (bottom - top) / (high - low)
                    points.extend((x, y))
                elif points:
                    self.draw_segment(points, color)
                    points = []
            self.draw_segment(points, color)
        self.set_frame(self.frame_index)

    def draw_segment(self, points, color):
        if len(points) >= 4:
            self.canvas.create_line(*points, fill=color, width=2)
        elif len(points) == 2:
            x, y = points
            self.canvas.create_oval(x-2, y-2, x+2, y+2, fill=color, outline="")

    def set_frame(self, index):
        self.frame_index = index
        self.canvas.delete("frame_cursor")
        if index is None or self.bounds is None:
            return
        left, right, top, bottom, count = self.bounds
        if 0 <= index < count:
            x = left + index * (right - left) / max(1, count - 1)
            self.canvas.create_line(x, top, x, bottom, fill="#475569", dash=(4, 3), tags="frame_cursor")

    def seek_at(self, event):
        if self.bounds is None:
            return
        left, right, _, _, count = self.bounds
        ratio = min(1, max(0, (event.x - left) / (right - left)))
        self.seek(round(ratio * (count - 1)))
