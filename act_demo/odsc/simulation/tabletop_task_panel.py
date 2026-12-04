"""Task text and episode controls for the tabletop simulator."""

import tkinter as tk
from tkinter import ttk


class TaskPanel:
    def __init__(self, initial_text, record, save, toggle, reset, *, smolvla=False):
        self.root = tk.Tk()
        self.root.title("SO-101 桌面仿真控制")
        height = 286 if record or toggle else 168
        self.root.geometry(f"540x{height}")
        self.root.minsize(430, height)
        self.root.protocol("WM_DELETE_WINDOW", self.root.withdraw)
        frame = ttk.Frame(self.root, padding=12)
        frame.pack(fill="both", expand=True)
        self.target = tk.StringVar(value="")
        self.current = tk.StringVar(value="")
        self.text = tk.StringVar(value=initial_text or "")
        self.status = tk.StringVar(value="")
        self.drag_sensitivity = tk.DoubleVar(value=0.6)
        self.object_damping = tk.DoubleVar(value=0.0)
        self.rtc_enabled = tk.BooleanVar(value=False)
        self.rtc_switch = None
        ttk.Label(frame, textvariable=self.target).pack(anchor="w")
        self.entry = ttk.Entry(frame, textvariable=self.text)
        if record or toggle:
            self.entry.pack(fill="x", pady=6)
            ttk.Label(frame, textvariable=self.current, wraplength=490).pack(anchor="w")
        slider = ttk.Frame(frame)
        slider.pack(fill="x", pady=5)
        ttk.Label(slider, text="物体拖动灵敏度").pack(side="left")
        percent = tk.StringVar(value="60%")
        ttk.Scale(slider, from_=0.35, to=1.30, variable=self.drag_sensitivity,
                  command=lambda value: percent.set(f"{float(value):.0%}")).pack(side="left", fill="x", expand=True, padx=8)
        ttk.Label(slider, textvariable=percent, width=5).pack(side="right")
        damping = ttk.Frame(frame)
        damping.pack(fill="x", pady=5)
        ttk.Label(damping, text="物体阻尼（越高越快停下）").pack(side="left")
        damping_text = tk.StringVar(value="0.0")
        ttk.Scale(damping, from_=0.0, to=8.0, variable=self.object_damping,
                  command=lambda value: damping_text.set(f"{float(value):.1f}")).pack(
                      side="left", fill="x", expand=True, padx=8)
        ttk.Label(damping, textvariable=damping_text, width=5).pack(side="right")
        if smolvla:
            self.rtc_switch = ttk.Checkbutton(frame, text="开启 RTC", variable=self.rtc_enabled)
            self.rtc_switch.pack(anchor="w")
        buttons = ttk.Frame(frame)
        buttons.pack(fill="x", pady=5)
        if record is not None:
            ttk.Button(buttons, text="开始录制 F7", command=record).pack(side="left")
            ttk.Button(buttons, text="保存本轮 F8", command=save).pack(side="left", padx=6)
        elif toggle is not None:
            ttk.Button(buttons, text="开始或暂停 Enter", command=toggle).pack(side="left")
        ttk.Button(buttons, text="重置场景 Z", command=reset).pack(side="left", padx=6)
        ttk.Label(frame, textvariable=self.status, wraplength=490).pack(anchor="w")

    def show(self):
        self.root.deiconify()
        self.root.lift()

    def update(self, target, suggestion, status, busy):
        self.target.set(f"目标 {target} · 任务文本留空时使用建议指令")
        self.current.set(self.text.get().strip() or suggestion)
        self.status.set(status)
        self.entry.configure(state="disabled" if busy else "normal")
        if self.rtc_switch is not None:
            self.rtc_switch.state(["disabled" if busy else "!disabled"])
        self.root.update()

    def close(self):
        self.root.destroy()
