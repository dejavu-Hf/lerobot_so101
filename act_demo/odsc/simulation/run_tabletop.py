"""SO-101 tabletop simulation, keyboard demonstrations, and policy rollout."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from math import ceil
import os
from pathlib import Path
import sys
import time

import glfw
import mujoco
import numpy as np

from mujoco_env.so101_env import SO101Env
from .act_viewer import ACTViewer
from .tabletop_recording import FPS, SIZE, VIEWS, TabletopRecorder, existing_info
from .tabletop_task_panel import TaskPanel
from .tabletop_contact import compile_tabletop
from .tabletop_objects import HOUSEHOLD, ORIGINAL, ORIGINAL_SCENE, SCENE, task_for


PREVIEWS = (("overview", "Overview"), ("top", "Top"), ("front", "Front"), ("egocentric", "Wrist"))


class ObjectPlacement:
    def __init__(self, model, data, objects):
        self.model = model
        self.data = data
        self.body_to_index = {model.body(name).id: index for index, name in enumerate(objects)}
        self.plate = model.body("plate")
        self.plate_mocap = model.body_mocapid[self.plate.id]
        self.probe = mujoco.MjData(model)
        self.point_jacobian = np.zeros((3, model.nv))
        self.object_dofs = [int(model.joint(f"{name}_free").dofadr[0]) for name in objects]
        self.base_damping = model.dof_damping.copy()
        self.damping_rate = 0.0
        self.drag = None
        self.grab_local = None
        self.target = None
        self.blocked = False
        self.sensitivity = 0.6

    def set_object_damping(self, rate):
        if rate == self.damping_rate:
            return
        for body, start in zip(self.body_to_index, self.object_dofs):
            coefficients = rate * np.r_[np.repeat(self.model.body_mass[body], 3),
                                        self.model.body_inertia[body]]
            index = slice(start, start + 6)
            self.model.dof_damping[index] = self.base_damping[index] + coefficients
        self.damping_rate = rate

    def end_drag(self):
        if self.drag is not None:
            self.data.xfrc_applied[self.drag[0]] = 0
        self.drag = None
        self.grab_local = None
        self.target = None
        self.blocked = False

    def update(self, viewer, selected, editable):
        if not editable:
            self.end_drag()
            return selected
        for event, x, y in viewer.mouse:
            if event == glfw.PRESS:
                self.end_drag()
                body, point = viewer.pick(x, y)
                if body in self.body_to_index:
                    selected = self.body_to_index[body]
                    rotation = self.data.xmat[body].reshape(3, 3)
                    self.grab_local = rotation.T @ (point - self.data.xpos[body])
                    self.drag = (body, float(point[2]), np.zeros(2), x, y)
                elif body == self.plate.id:
                    position = self.data.mocap_pos[self.plate_mocap, :2]
                    self.drag = (body, float(point[2]), position - point[:2], x, y)
            elif self.drag is not None:
                if event == glfw.RELEASE:
                    self.end_drag()
                else:
                    self.move(viewer, x, y)
        return selected

    def move(self, viewer, x, y):
        body, height, offset, press_x, press_y = self.drag
        # A click selects the target without changing its pose.
        if self.target is None and abs(x - press_x) + abs(y - press_y) < 2:
            return
        hit = viewer.cursor_at_height(x, y, height)
        if hit is None:
            return
        table = self.model.geom("table")
        center = self.data.geom_xpos[table.id]
        half_size = table.size[:2] - 0.04
        xy = np.clip(hit + offset, center[:2] - half_size, center[:2] + half_size)
        if body == self.plate.id:
            self.blocked = self.sweep_plate(xy)
        else:
            self.target = xy

    def overlaps(self, dragged_body):
        mujoco.mj_fwdPosition(self.model, self.probe)
        depths = {}
        for contact in self.probe.contact:
            first = self.model.geom_bodyid[contact.geom1]
            second = self.model.geom_bodyid[contact.geom2]
            if first == dragged_body:
                other = second
            elif second == dragged_body:
                other = first
            else:
                continue
            if other in self.body_to_index and contact.dist < -0.0001:
                depths[other] = max(depths.get(other, 0.0), -contact.dist)
        return depths

    def sweep_plate(self, destination):
        start = self.data.mocap_pos[self.plate_mocap, :2].copy()
        delta = destination - start
        count = max(1, int(np.ceil(np.linalg.norm(delta) / 0.002)))
        self.probe.qpos[:] = self.data.qpos
        self.probe.mocap_pos[:] = self.data.mocap_pos
        overlaps = self.overlaps(self.plate.id)
        blocked = False
        for step in range(1, count + 1):
            xy = start + delta * (step / count)
            self.probe.mocap_pos[self.plate_mocap, :2] = xy
            contacts = self.overlaps(self.plate.id)
            if any(depth > overlaps.get(body, 0.0) + 1e-6 for body, depth in contacts.items()):
                blocked = True
                break
            overlaps = contacts
            self.data.mocap_pos[self.plate_mocap, :2] = xy
        mujoco.mj_forward(self.model, self.data)
        return blocked

    def step(self, count):
        if self.drag is None or self.target is None:
            mujoco.mj_step(self.model, self.data, nstep=count)
            return

        body, height, _, _, _ = self.drag
        mass = self.model.body_mass[body]
        # Keep a little clearance when approaching the raised plate.
        plate = self.model.geom("plate_floor")
        distance = np.linalg.norm(self.target - self.data.mocap_pos[self.plate_mocap, :2])
        clearance = np.clip((plate.size[0] + 0.025 - distance) / 0.025, 0, 1) * 0.012
        for _ in range(count):
            # Apply a damped pull at the surface point grabbed by the cursor.
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            rotation = self.data.xmat[body].reshape(3, 3)
            point = self.data.xpos[body] + rotation @ self.grab_local
            mujoco.mj_jac(self.model, self.data, self.point_jacobian, None, point, body)
            velocity = self.point_jacobian @ self.data.qvel
            horizontal = 26 * self.sensitivity * (self.target - point[:2])
            speed = np.linalg.norm(horizontal)
            maximum_speed = 0.7 * self.sensitivity
            if speed > maximum_speed:
                horizontal *= maximum_speed / speed
            vertical = np.clip(22 * (height + clearance - point[2]), -0.2, 0.2)
            maximum_acceleration = 50 * self.sensitivity
            acceleration = np.clip(60 * (np.r_[horizontal, vertical] - velocity),
                                   [-maximum_acceleration, -maximum_acceleration, -16],
                                   [maximum_acceleration, maximum_acceleration, 12])
            force = mass * acceleration
            self.data.xfrc_applied[body, :3] = force
            self.data.xfrc_applied[body, 3:] = np.cross(point - self.data.xipos[body], force)
            mujoco.mj_step(self.model, self.data)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--object", choices=[*HOUSEHOLD, *ORIGINAL], default="sponge")
    parser.add_argument("--record-dir", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--backbone-dir", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--task")
    parser.add_argument("--previews", default=",".join(name for name, _ in PREVIEWS),
                        help="Comma-separated corner camera previews, or an empty string")
    parser.add_argument("--max-steps", type=int)
    args = parser.parse_args()
    if args.record_dir and args.checkpoint:
        parser.error("Choose keyboard recording or checkpoint inference.")
    if args.record_dir:
        try:
            existing_info(args.record_dir)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    enabled_previews = {name.strip() for name in args.previews.split(",") if name.strip()}
    if not enabled_previews <= {name for name, _ in PREVIEWS}:
        parser.error("Preview cameras must be overview, top, front or egocentric.")

    scene, labels = (SCENE, HOUSEHOLD) if args.object in HOUSEHOLD else (ORIGINAL_SCENE, ORIGINAL)
    objects = tuple(labels)
    names = tuple(english for _, english in labels.values())
    robot = SO101Env(scene, show_viewer=False, flexible_pitch=True, model=compile_tabletop(scene))
    model, data = robot.env.model, robot.env.data
    selected = objects.index(args.object)
    placement = ObjectPlacement(model, data, objects)
    pending = None
    discard_pending = False
    actions = deque()
    rtc_queue = None
    rtc_started_at = 0.0
    rtc_start_index = 0
    rtc_delay = 0
    keys = set()
    viewer = recorder = panel = policy = worker = None
    running = recording = False
    frames = steps = 0
    status = ""
    panel_status = ""
    episode_task = ""

    def observation():
        return viewer.observation(SIZE, views=VIEWS, state=robot.get_joint_state())

    def suggestion():
        return task_for(objects[selected])

    def task():
        text = panel.text.get() if panel is not None else args.task or ""
        return text.strip() or suggestion()

    try:
        if args.record_dir:
            recorder = TabletopRecorder(args.record_dir, robot.joint_names)
        if args.checkpoint:
            root = SCENE.parents[2]
            cache = root / "so101_runs" / "cache" / "huggingface"
            os.environ.setdefault("HF_HOME", str(cache))
            cuda_runtime = root / ".cuda-runtime"
            if (args.device == "cuda" and Path(sys.prefix).resolve() == (root / ".env-act").resolve()
                    and (cuda_runtime / "torch" / "__init__.py").is_file()):
                sys.path.insert(0, str(cuda_runtime))
            print(f"Loading tabletop policy from {args.checkpoint.resolve()}", flush=True)
            from .tabletop_policy import TabletopPolicy

            policy = TabletopPolicy(args.checkpoint.resolve(), args.device, SIZE, backbone_dir=args.backbone_dir)
            print(f"Tabletop policy ready on {policy.device}.", flush=True)
            worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tabletop-policy")
        viewer = ACTViewer(model, data, keys.add, title="SO-101 Tabletop", repeat_keys=False,
                           previews=PREVIEWS, enabled_previews=enabled_previews)
        viewer.set_camera("overview")
        viewer.draw(f"Target {names[selected]}")
        panel = TaskPanel(args.task, (lambda: keys.add(glfw.KEY_F7)) if recorder else None,
                          lambda: keys.add(glfw.KEY_F8),
                          (lambda: keys.add(glfw.KEY_ENTER)) if policy else None,
                          lambda: keys.add(glfw.KEY_Z),
                          smolvla=policy is not None and policy.config.type == "smolvla")
        physics_steps = round(1 / (FPS * model.opt.timestep))
        while not glfw.window_should_close(viewer.window):
            tick = time.perf_counter()
            glfw.poll_events()
            if glfw.KEY_ESCAPE in keys:
                break
            previous_selection = selected
            was_dragging = placement.drag is not None
            can_place = not recording
            selected = placement.update(viewer, selected, editable=can_place)
            scene_edited = was_dragging or placement.drag is not None or selected != previous_selection
            if policy and scene_edited:
                actions.clear()
                if rtc_queue is not None:
                    rtc_queue.clear()
                discard_pending |= pending is not None
            if glfw.KEY_Z in keys:
                if recording:
                    recorder.finish(save=False)
                recording = running = False
                frames = 0
                actions.clear()
                if rtc_queue is not None:
                    rtc_queue.clear()
                discard_pending |= pending is not None
                placement.end_drag()
                robot.reset()
                status = "Scene reset"

            if policy:
                if (glfw.KEY_ENTER in keys and placement.drag is None
                        and (running or pending is None)):
                    running = not running
                    actions.clear()
                    if running:
                        rtc_queue = policy.configure_rtc(panel.rtc_enabled.get())
                        rtc_delay = 0
                        policy.reset()
                    else:
                        if rtc_queue is not None:
                            rtc_queue.clear()
                        discard_pending |= pending is not None
                if pending is not None and pending.done():
                    result = pending.result()
                    if not discard_pending and rtc_queue is not None:
                        elapsed = time.perf_counter() - rtc_started_at
                        rtc_delay = ceil(elapsed * FPS)
                        consumed = rtc_queue.get_action_index() - rtc_start_index
                        rtc_queue.merge(*result, consumed, rtc_start_index)
                        print(f"RTC: {elapsed:.2f}s per chunk, {consumed} actions executed during inference, "
                              f"{rtc_queue.qsize()} queued", flush=True)
                    elif not discard_pending:
                        actions.extend(result)
                    pending = None
                    discard_pending = False
                if running and placement.drag is None:
                    if rtc_queue is not None:
                        lookahead = min(policy.config.chunk_size - 1, max(10, rtc_delay + 5))
                        if pending is None and rtc_queue.qsize() <= lookahead:
                            prefix = rtc_queue.get_left_over()
                            if prefix is not None and not len(prefix):
                                prefix = None
                            delay = min(rtc_delay, len(prefix) - 1) if prefix is not None else 0
                            rtc_start_index = rtc_queue.get_action_index()
                            rtc_started_at = time.perf_counter()
                            pending = worker.submit(policy.predict_rtc, observation(), task(), prefix, delay)
                        action = rtc_queue.get()
                        if action is not None:
                            action = action.numpy()
                    elif not actions and pending is None:
                        pending = worker.submit(policy.predict, observation(), task())
                        action = None
                    else:
                        action = actions.popleft() if actions else None
                    if action is not None:
                        action = np.asarray(action)
                        if action.shape != (6,) or not np.isfinite(action).all():
                            raise ValueError("Policy returned invalid joint targets.")
                        robot.q[:] = np.clip(action, robot.limits[:, 0], robot.limits[:, 1])
            else:
                if recorder and not recording and glfw.KEY_F7 in keys and placement.drag is None:
                    try:
                        recorder.start()
                    except (OSError, ValueError, RuntimeError) as exc:
                        panel_status = str(exc)
                    else:
                        episode_task = task()
                        recording = True
                        frames = 0
                if recording and frames and glfw.KEY_F8 in keys:
                    recorder.finish(save=True)
                    recording = False
                    status = f"Saved episode ({frames} frames)"
                    panel_status = f"已保存 {frames} 帧 · {episode_task}"
                    print(f"{status} to {args.record_dir}", flush=True)
                if placement.drag is None:
                    control, _ = robot.teleop_robot(pressed=lambda key: key in keys,
                                                   held=lambda key: glfw.get_key(viewer.window, key) == glfw.PRESS)
                    robot.step(control)
                if recording:
                    recorder.dataset.add_frame(
                        {**observation(), "action": robot.q.astype(np.float32), "task": episode_task}
                    )
                    frames += 1

            data.ctrl[robot.actuator_indices] = robot.q
            placement.sensitivity = panel.drag_sensitivity.get()
            placement.set_object_damping(panel.object_damping.get())
            placement.step(physics_steps)
            mujoco.mj_forward(model, data)
            if policy:
                controls = "Enter start/pause | F6 task panel | Z reset | Esc exit"
                mode = "Computing actions" if pending is not None else "Running policy" if running else "Policy ready"
                if rtc_queue is not None and running:
                    mode += f" | RTC ON ({rtc_queue.qsize()} queued)"
                    if rtc_queue.empty() and pending is not None:
                        mode += " | Waiting for actions"
            else:
                if robot.control_mode == "joints":
                    controls = ("A/D base | W/S shoulder | R/F elbow\n"
                                "Up/Down wrist pitch | Q/E wrist roll | Space gripper | J TCP")
                else:
                    controls = ("WASD move | R/F lift | Up/Down set pitch\n"
                                "Left/Right yaw | Q/E wrist roll | Space gripper | J joints")
                controls += " | Z reset"
                mode = f"Recording {frames} frames" if recording else robot.get_preview_status()
                controls += "\nF6 controls | Esc exit"
                if args.record_dir:
                    controls += " | F6 task panel | F7 record | F8 save"
            if can_place:
                controls += "\nClick an object to select | Drag objects or plate"
            controls += "\nTop buttons toggle previews | Click a preview to switch"
            feedback = "Blocked by another object" if placement.blocked else status
            viewer.draw(f"Target {names[selected]} | {mode}\n{controls}\n{feedback}")
            if panel is not None:
                show_panel = glfw.KEY_F6 in keys
                if show_panel:
                    panel.show()
                # Panel callbacks queue input for the next simulation iteration.
                keys.clear()
                panel.update(names[selected], suggestion(), panel_status or mode,
                             recording or running or pending is not None)
            else:
                keys.clear()
            viewer.mouse.clear()
            steps += 1
            if args.max_steps and steps >= args.max_steps:
                break
            time.sleep(max(0, 1 / FPS - (time.perf_counter() - tick)))
    finally:
        if viewer is not None:
            viewer.close()
        if worker is not None:
            worker.shutdown(cancel_futures=True)
        if recorder is not None:
            recorder.finish(save=False)
        if panel is not None:
            panel.close()


if __name__ == "__main__":
    main()
