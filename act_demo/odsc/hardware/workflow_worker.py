"""Run LeRobot's official workflows behind the Windows desktop panel."""

import builtins
import importlib
import json
import queue
import sys
import threading
import _thread
import time


class TrainingPaused(Exception):
    pass


def install_training_callbacks(tool, stop_requested):
    should_save = tool.should_save_checkpoint
    update_last = tool.update_last_checkpoint
    make_accelerator = tool.make_accelerator
    last_time = last_step = mean_step = last_report = 0
    device = None

    def build_accelerator(config):
        nonlocal device
        accelerator = make_accelerator(config)
        device = accelerator.device
        return accelerator

    def report(step, save_freq, total_steps):
        nonlocal last_time, last_step, mean_step, last_report
        now = time.perf_counter()
        if last_time and step > last_step:
            elapsed = (now - last_time) / (step - last_step)
            mean_step = elapsed if mean_step == 0 else 0.2 * elapsed + 0.8 * mean_step
        last_time, last_step = now, step
        stop = stop_requested.is_set()
        saving = should_save(step, save_freq, total_steps) or stop
        if saving or now - last_report >= 0.35:
            memory = tool.torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else None
            progress = dict(step=step, total=total_steps, seconds_per_step=mean_step,
                            memory=memory, saving=saving)
            # tqdm can leave an unfinished stderr line in the merged output stream.
            print("\n@train_progress " + json.dumps(progress), flush=True)
            last_report = now
        return saving

    def checkpoint_saved(directory):
        update_last(directory)
        print(f"@train_checkpoint {directory}", flush=True)
        if stop_requested.is_set():
            raise TrainingPaused

    tool.make_accelerator = build_accelerator
    tool.should_save_checkpoint = report
    tool.update_last_checkpoint = checkpoint_saved


def main():
    operation, *arguments = sys.argv[1:]
    sys.argv = [f"lerobot-{operation}", *arguments]
    tool = importlib.import_module(f"lerobot.scripts.lerobot_{operation}")
    run_with_gui(operation, tool)


def run_with_gui(operation, tool):
    input_queue = queue.Queue()
    events = dict(exit_early=False, rerecord_episode=False, stop_recording=False)
    rollout_stop = None
    range_done = threading.Event()
    stop_training = threading.Event()
    preview = None

    def prompt(message=""):
        print(f"@prompt {message}", flush=True)
        answer = input_queue.get()
        if answer == "stop":
            raise KeyboardInterrupt
        return "c" if answer == "recalibrate" else ""

    def receive():
        for line in sys.stdin:
            command = line.strip()
            if command in ("continue", "recalibrate"):
                input_queue.put(command)
            elif command == "range-done":
                range_done.set()
            elif command == "stop":
                if waiting_for_input.is_set():
                    input_queue.put(command)
                elif operation == "record":
                    events.update(exit_early=True, stop_recording=True)
                elif operation == "train" and training_callbacks:
                    stop_training.set()
                elif operation == "rollout" and rollout_stop is not None:
                    rollout_stop.set()
                else:
                    _thread.interrupt_main()
            elif operation == "record" and command in ("next", "retry"):
                events.update(exit_early=True, rerecord_episode=(command == "retry"))

    waiting_for_input = threading.Event()
    training_callbacks = operation == "train" and all(
        hasattr(tool, name) for name in ("should_save_checkpoint", "update_last_checkpoint", "make_accelerator")
    )
    if training_callbacks:
        install_training_callbacks(tool, stop_training)

    def gui_input(message=""):
        waiting_for_input.set()
        try:
            return prompt(message)
        finally:
            waiting_for_input.clear()

    if operation == "record":
        tool.init_keyboard_listener = lambda: (None, events)
        if hasattr(tool, "log_visualization_data"):
            from .camera_preview import PreviewPublisher

            preview = PreviewPublisher()
            original_loop = tool.record_loop
            original_log = tool.log_visualization_data

            def preview_loop(**kwargs):
                cameras = tuple(kwargs["robot"].cameras)
                recording = kwargs.get("dataset") is not None

                def show_frame(_mode, *, observation, **_options):
                    preview.capture(observation, cameras, recording)

                tool.log_visualization_data = show_frame
                try:
                    return original_loop(**{**kwargs, "display_data": True})
                finally:
                    tool.log_visualization_data = original_log

            tool.record_loop = preview_loop
    elif operation == "rollout":
        original_handler = tool.ProcessSignalHandler

        def signal_handler(*args, **kwargs):
            nonlocal rollout_stop
            handler = original_handler(*args, **kwargs)
            rollout_stop = handler.shutdown_event
            return handler

        tool.ProcessSignalHandler = signal_handler
    if operation in ("record", "calibrate", "rollout"):
        builtins.input = gui_input
        from lerobot.motors import motors_bus

        original_ranges = motors_bus.SerialMotorsBus.record_ranges_of_motion
        motors_bus.enter_pressed = range_done.is_set

        def record_ranges(bus, motors=None, display_values=True):
            range_done.clear()
            print("@range 请缓慢移动各关节到两端。完成后点击「完成范围标定」。", flush=True)
            return original_ranges(bus, motors, display_values=False)

        motors_bus.SerialMotorsBus.record_ranges_of_motion = record_ranges
    threading.Thread(target=receive, daemon=True).start()
    try:
        tool.main()
    except TrainingPaused:
        print("训练已暂停，检查点已保存。", flush=True)
        raise SystemExit(130)
    except KeyboardInterrupt:
        print("Stopped by operator", flush=True)
        raise SystemExit(130)
    finally:
        if preview is not None:
            preview.close()


if __name__ == "__main__":
    main()
