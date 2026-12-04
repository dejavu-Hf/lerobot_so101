"""Collect successful scripted, contact-based SO-101 tabletop demonstrations."""

import argparse
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares

from mujoco_env.so101_env import SO101Env
from .tabletop_objects import HOUSEHOLD, ORIGINAL, ORIGINAL_SCENE, SCENE, task_for
from .tabletop_recording import FPS, SIZE, VIEWS, TabletopRecorder
from .tabletop_contact import compile_tabletop


class Collector:
    def __init__(self, original=False):
        scene = ORIGINAL_SCENE if original else SCENE
        self.objects = tuple(ORIGINAL if original else HOUSEHOLD)
        self.robot = SO101Env(scene, show_viewer=False, model=compile_tabletop(scene))
        self.model, self.data = self.robot.env.model, self.robot.env.data
        self.kinematics = mujoco.MjData(self.model)
        self.hand = self.model.body("gripper").id
        self.tcp = np.array([0.008, 0, -0.088])
        self.limit = self.robot.limits[:5].T
        self.physics_steps = round(1 / (FPS * self.model.opt.timestep))

    def ik(self, position, yaw, start):
        axis = np.array([np.cos(yaw), np.sin(yaw), 0.])

        def residual(q):
            self.kinematics.qpos[self.robot.qpos_indices[:5]] = q
            mujoco.mj_kinematics(self.model, self.kinematics)
            rotation = self.kinematics.xmat[self.hand].reshape(3, 3)
            tcp = self.kinematics.xpos[self.hand] + rotation @ self.tcp
            return np.r_[8 * (tcp - position), .30 * (rotation[:, 2] - [0, 0, 1]),
                         .18 * (rotation[:, 0] - axis)]

        return least_squares(residual, np.clip(start, self.limit[0] + 1e-5, self.limit[1] - 1e-5),
                             bounds=self.limit, max_nfev=55).x

    def setup(self, target, seed):
        self.robot.reset()
        rng = np.random.default_rng(seed)
        joint = self.model.joint(f"{target}_free")
        address = joint.qposadr[0]
        pose = self.model.qpos0[address:address + 7].copy()
        pose[:2] = [.23, -.07] + rng.uniform(-.012, .012, 2)
        angle = rng.uniform(-.12, .12)
        if target == "bottle":
            reference = np.random.default_rng(120000)
            pose[:2] = [.23, -.07] + reference.uniform(-.012, .012, 2)
            angle = reference.uniform(-.12, .12)
            if seed != 120000:
                pose[:2] += rng.uniform(-.002, .002, 2)
                angle += rng.uniform(-.019, .019)
            pose[2] = .016
            pose[3:] = np.array([np.cos(angle / 2), np.cos(angle / 2),
                                 np.sin(angle / 2), np.sin(angle / 2)]) / np.sqrt(2)
        else:
            pose[3:] = [np.cos(angle / 2), 0, 0, np.sin(angle / 2)]
        self.data.qpos[address:address + 7] = pose
        spares = [name for name in self.objects if name != target]
        for name, y in zip(spares, (-.17, -.035, .10)):
            index = self.model.joint(f"{name}_free").qposadr[0]
            self.data.qpos[index:index + 2] = [.45, y]
            self.data.qvel[self.model.joint(f"{name}_free").dofadr[0]:][:6] = 0
        self.data.qvel[joint.dofadr[0]:joint.dofadr[0] + 6] = 0
        self.plate = np.array([.215, .080]) + rng.uniform(-.006, .006, 2)
        self.data.mocap_pos[self.model.body_mocapid[self.model.body("plate").id], :2] = self.plate
        mujoco.mj_forward(self.model, self.data)
        mujoco.mj_step(self.model, self.data, nstep=100)
        mujoco.mj_forward(self.model, self.data)
        self.body = self.model.body(target).id
        self.target = target
        return self.data.xpos[self.body].copy()

    def actions(self, object_position, yaw, height, shift, close):
        pick = object_position + np.array([*shift, height])
        drop = np.array([*self.plate, .013 if self.target == "bottle" else pick[2] + .019])
        clearance = np.array([0, 0, .085])
        stages = ((pick + clearance, 1.35, 38), (pick, 1.35, 32), (pick, close, 30),
                  (pick + clearance, close, 34), (drop + clearance, close, 45),
                  (drop, close, 45 if self.target == "bottle" else 35),
                  (drop, 1.35, 65 if self.target == "bottle" else 29), (drop + clearance, 1.35, 32))
        start = self.robot.get_joint_state().astype(float)
        for location, jaw, count in stages:
            goal = np.r_[self.ik(location, yaw, start[:5]), jaw]
            for progress in np.linspace(0, 1, count + 1)[1:]:
                mix = progress**2 * (3 - 2 * progress)
                yield start + mix * (goal - start)
            start = goal
        for _ in range(25):
            yield start

    def step(self, action):
        self.data.ctrl[self.robot.actuator_indices] = action
        mujoco.mj_step(self.model, self.data, nstep=self.physics_steps)
        mujoco.mj_forward(self.model, self.data)

    def success(self, initial, max_height):
        position = self.data.xpos[self.body]
        floor = self.model.geom("plate_floor").id
        contact = any(floor in (c.geom1, c.geom2)
                      and self.body in (self.model.geom_bodyid[c.geom1], self.model.geom_bodyid[c.geom2])
                      for c in self.data.contact)
        return (max_height > initial[2] + .045 and contact
                and np.linalg.norm(position[:2] - self.plate) < .038
                and self.robot.get_joint_state()[-1] > .9)

    def trial(self, name, seed, parameters, renderer=None, dataset=None):
        initial = self.setup(name, seed)
        max_height = initial[2]
        task = task_for(name)
        for action in self.actions(initial, *parameters):
            if dataset is not None:
                frame = {"observation.state": self.robot.get_joint_state(), "action": action.astype(np.float32),
                         "task": task}
                for feature, camera in VIEWS:
                    renderer.update_scene(self.data, camera=camera, scene_option=self.render_option)
                    frame[f"observation.images.{feature}"] = renderer.render().copy()
                dataset.add_frame(frame)
            self.step(action)
            max_height = max(max_height, self.data.xpos[self.body, 2])
        return self.success(initial, max_height), max_height - initial[2], self.data.xpos[self.body].copy()


def candidates(seed, target):
    rng = np.random.default_rng(seed + 23000)
    if target == "bottle":
        yield .01144233, .00602219, np.array([.00136284, -.00341408]), -.10635374
        for _ in range(40):
            yaw = rng.uniform(-.075, .075)
            yield yaw, rng.uniform(.002, .013), rng.uniform([-.004, -.009], [.007, .002]), rng.uniform(-.15, -.08)
        return
    base_height = {"mug": .014, "cube": .006, "block": .005}.get(target, .005)
    if target in HOUSEHOLD:
        for yaw in (np.pi / 2, -np.pi / 2, 0., np.pi):
            yield yaw, base_height, np.zeros(2), -.13
    for attempt in range(60):
        yaw = (0., np.pi / 2, -np.pi / 2, np.pi)[attempt % 4] + rng.uniform(-.18, .18)
        height = base_height + rng.uniform(-.012, .016)
        shift = rng.uniform(-.010, .010, 2)
        yield yaw, height, shift, -.13


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--per-object", type=int, default=20)
    parser.add_argument("--object", choices=[*HOUSEHOLD, *ORIGINAL], action="append")
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    objects = args.object or tuple(HOUSEHOLD)
    original = objects[0] in ORIGINAL
    if any((name in ORIGINAL) != original for name in objects):
        parser.error("Collect each tabletop scene in a separate run.")
    collector = Collector(original)
    renderer = None
    if not args.probe:
        if args.output is None:
            parser.error("A dataset output directory is required.")
        recorder = TabletopRecorder(args.output, collector.robot.joint_names)
        renderer = mujoco.Renderer(collector.model, SIZE, SIZE)
        collector.render_option = mujoco.MjvOption()
        collector.render_option.geomgroup[3:5] = 0
    count = Counter()
    try:
        for name in objects:
            for index in range(args.per_object * 4):
                if count[name] >= args.per_object:
                    break
                seed = 100000 + collector.objects.index(name) * 10000 + index
                for attempt, parameters in enumerate(candidates(seed, name), 1):
                    passed, lift, end = collector.trial(name, seed, parameters)
                    if passed:
                        if renderer:
                            recorder.start()
                            try:
                                replay_ok, _, _ = collector.trial(name, seed, parameters, renderer, recorder.dataset)
                                if not replay_ok:
                                    raise RuntimeError("Recorded rollout did not reproduce its verified success.")
                            except BaseException:
                                recorder.finish(save=False)
                                raise
                            recorder.finish(save=True)
                        count[name] += 1
                        print(f"{name} {count[name]}/{args.per_object}, attempt {attempt}, lift {lift:.3f} m",
                              flush=True)
                        break
                    if args.probe and attempt % 8 == 0:
                        print(f"Probe {name} attempt {attempt}: lift {lift:.3f}, end {end.round(3)}", flush=True)
                else:
                    print(f"Skipping unsuccessful layout for {name}, seed {seed}.", flush=True)
            if count[name] != args.per_object:
                raise RuntimeError(f"Collected only {count[name]} successful {name} episodes.")
    finally:
        if renderer:
            renderer.close()


if __name__ == "__main__":
    main()
