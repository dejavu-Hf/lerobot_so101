"""Run the ODSC SO-101 ACT checkpoint in its matching MuJoCo scene."""

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty, SimpleQueue

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "checkpoint"
RUNTIME_FILES = {
    "kitting_environment.py": "4d54fc5fa489de0e13926d4cd3ae9ee50016599d9f1d459d5b0bfd624a996d47",
    "render_backend.py": "2bc9b75e96fa5c8e3539c591a8b2dc7b3ef130d7bf4a2d29409fe80f96c4938a",
    "task-v6.json": "a7e69915539b0a856d6c7ac6fffeb7dffebb6195869c3030e24456050b6889fe",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-dir", type=Path, default=ROOT / "scene",
                        help="ODSC scene directory containing assets/scene.xml")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT,
                        help="Local checkpoint directory for this ODSC task")
    parser.add_argument("--object", choices=["tape", "bottle", "socket", "screwdriver", "bracket"],
                        default="tape")
    parser.add_argument("--layout", choices=list("ABCDE"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--camera", choices=["overview", "top", "wrist_cam", "wide", "inspection"],
                        default="overview")
    parser.add_argument("--headless", action="store_true", help="Do not open the viewer")
    parser.add_argument("--once", action="store_true", help="Close the viewer after one episode")
    parser.add_argument("--max-steps", type=int, default=650)
    args = parser.parse_args()
    if args.max_steps < 1:
        parser.error("--max-steps must be positive")
    if args.seed is not None and args.seed < 0:
        parser.error("--seed must be non-negative")

    scene_dir = args.scene_dir.resolve()
    checkpoint = args.checkpoint.resolve()
    if not (scene_dir / "assets" / "scene.xml").is_file():
        parser.error(f"ODSC scene directory must contain assets/scene.xml: {scene_dir}")
    if not (checkpoint / "model.safetensors").is_file():
        parser.error(f"Checkpoint directory must contain model.safetensors: {checkpoint}")
    manifest_path = checkpoint / "manifest.json"
    if not manifest_path.is_file():
        manifest_path = CHECKPOINT / "manifest.json"
    if manifest_path.is_file():
        presets = json.loads(manifest_path.read_text(encoding="utf-8"))["guided_examples"]
    else:
        presets = {}
    runtime_dir = ROOT / "scene"
    if not all((runtime_dir / name).is_file() for name in RUNTIME_FILES):
        runtime_dir = scene_dir
        for name, expected in RUNTIME_FILES.items():
            file = runtime_dir / name
            if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest() != expected:
                parser.error(f"Include the original ODSC task files with the relocated scene: {file}")
    sys.path.insert(0, str(runtime_dir))

    import glfw
    import numpy as np
    import torch
    import kitting_environment
    import mujoco
    from ..shared.act_policy import ACTInference

    preset = presets.get(args.object, {})
    layout = args.layout or preset.get("layout", "C")
    seed = args.seed if args.seed is not None else preset.get("seed", 0)
    try:
        inference = ACTInference(checkpoint, args.device)
    except ValueError as exc:
        parser.error(str(exc))
    device = inference.device.type
    print(f"SO-101 ACT | {device.upper()} | {args.object} / {layout} / seed {seed}", flush=True)

    from .act_viewer import ACTViewer

    # Reuse the ODSC task code while allowing the paired scene assets to live elsewhere.
    kitting_environment.ROOT = scene_dir
    env = kitting_environment.Kitting()
    env.reset(args.object, layout=layout, seed=seed)
    home = env.state()
    home_ctrl = env.data.ctrl.copy()
    home_poses = {item: env.data.qpos[address:address + 7].copy()
                  for item, address in env.addresses.items()}
    body_items = {body: item for item, body in env.bodies.items()}
    marker = env.model.body("active_marker").id
    floor = env.model.geom("basket_floor").id
    force = np.zeros(6)
    keys = SimpleQueue()
    cameras = dict(zip("12345", ["overview", "top", "wrist_cam", "wide", "inspection"]))
    arrows = {glfw.KEY_LEFT: (-0.01, 0), glfw.KEY_RIGHT: (0.01, 0),
              glfw.KEY_DOWN: (0, -0.01), glfw.KEY_UP: (0, 0.01)}

    def mark_target():
        env.model.body_pos[marker, :2] = env.position()[:2]
        env._inspection_camera()
        mujoco.mj_forward(env.model, env.data)

    def move_item(item, xy):
        address = env.addresses[item]
        pose = env.data.qpos[address:address + 7]
        pose[:] = home_poses[item]
        pose[:2] = np.clip(xy, [0.12, -0.27], [0.62, 0.34])
        env.data.qvel[env.model.joint(f"item_{item}_free").dofadr[0]:][:6] = 0
        mark_target()

    def tray_contact():
        item = env.bodies[env.object_id]
        for index, contact in enumerate(env.data.contact):
            if contact.geom1 == floor:
                other = contact.geom2
            elif contact.geom2 == floor:
                other = contact.geom1
            else:
                continue
            if env.model.geom_bodyid[other] == item:
                mujoco.mj_contactForce(env.model, env.data, index, force)
                if force[0] > 0:
                    return True
        return False

    viewer = None
    placing = not (args.headless or args.once)
    paused = False
    dragged = None
    return_from = None
    last_start = None
    message = ""
    needs_settle = False
    pending_actions = None
    worker = ThreadPoolExecutor(max_workers=1) if not args.headless else None

    def start_episode():
        nonlocal placing, paused, dragged, steps, stable_steps, queries, started, last_start, needs_settle
        nonlocal pending_actions
        placing = paused = False
        dragged = None
        if needs_settle:
            for _ in range(100):
                mujoco.mj_step(env.model, env.data)
            mark_target()
            needs_settle = False
        env.initial = {item: env.position(item) for item in env.specs}
        env.max_height = float(env.initial[env.object_id][2])
        env.max_spare_displacement = 0.
        last_start = (env.object_id, env.data.qpos.copy(), env.data.qvel.copy(),
                      env.model.body_pos[marker].copy())
        inference.reset_processors()
        steps = stable_steps = queries = 0
        pending_actions = None
        started = time.perf_counter()
        if viewer:
            viewer.set_camera(args.camera)
        print(f"Starting ACT on {env.object_id} at {env.initial[env.object_id][:2].round(4).tolist()}",
              flush=True)

    steps = stable_steps = queries = 0
    started = 0.0
    action_chunk = None
    try:
        if not args.headless:
            viewer = ACTViewer(env.model, env.data, keys.put)
            viewer.set_camera("top" if placing else args.camera)
            viewer.draw("SO-101 ACT")
        if not placing:
            start_episode()

        with torch.inference_mode():
            while viewer is None or not glfw.window_should_close(viewer.window):
                tick = time.perf_counter()
                if viewer:
                    glfw.poll_events()
                    for event, x, y in viewer.mouse:
                        if not placing or event == glfw.RELEASE:
                            dragged = None
                        elif event == glfw.PRESS:
                            body, point = viewer.pick(x, y)
                            item = body_items.get(body)
                            if item is not None:
                                env.object_id = item
                                env.spec = env.specs[item]
                                mark_target()
                                hit = viewer.cursor_at_height(x, y, point[2])
                                if hit is not None:
                                    dragged = (item, point[2], env.position(item)[:2] - hit)
                        elif dragged is not None:
                            item, height, offset = dragged
                            hit = viewer.cursor_at_height(x, y, height)
                            if hit is not None:
                                move_item(item, hit + offset)
                                needs_settle = True
                    viewer.mouse.clear()

                try:
                    keycode = keys.get_nowait()
                except Empty:
                    keycode = None
                key = chr(keycode) if keycode is not None and 32 <= keycode <= 126 else ""
                if key == "Q" or keycode == glfw.KEY_ESCAPE:
                    break
                if key == "M" and viewer:
                    if pending_actions is not None:
                        pending_actions.cancel()
                        pending_actions = None
                    env.reset(args.object, layout=layout, seed=seed)
                    placing = True
                    paused = needs_settle = False
                    return_from = dragged = last_start = None
                    message = ""
                    viewer.set_camera("top")
                if placing and keycode in arrows:
                    move_item(env.object_id, env.position()[:2] + arrows[keycode])
                    needs_settle = True
                if placing and keycode in (glfw.KEY_ENTER, glfw.KEY_KP_ENTER):
                    start_episode()
                if placing and key == "R" and last_start:
                    item, qpos, qvel, marker_pos = last_start
                    env.data.qpos[:] = qpos
                    env.data.qvel[:] = qvel
                    env.model.body_pos[marker] = marker_pos
                    env.object_id, env.spec = item, env.specs[item]
                    env._inspection_camera()
                    mujoco.mj_forward(env.model, env.data)
                    needs_settle = False
                    start_episode()
                if key == "P" and not placing and return_from is None:
                    paused = not paused
                if key in cameras:
                    viewer.set_camera(cameras[key])

                if return_from is not None:
                    progress = min(1., tick - return_started)
                    blend = progress * progress * (3. - 2. * progress)
                    # Animate the simulator reset while preserving the final object poses.
                    env.data.qpos[:6] = (1. - blend) * return_from + blend * home
                    env.data.qvel[:6] = 0
                    mujoco.mj_forward(env.model, env.data)
                    if progress == 1.:
                        env.data.ctrl[:] = home_ctrl
                        return_from = None
                        placing = True
                        mark_target()
                        viewer.set_camera("top")
                elif not placing and not paused:
                    chunk_index = steps % inference.config.n_action_steps
                    if chunk_index == 0 and viewer and pending_actions is None:
                        viewer.draw(f"Target: {env.object_id}  |  {device.upper()}"
                                    "\nCapturing cameras and computing ACT actions...")
                        pending_actions = worker.submit(inference.predict, inference.prepare(viewer.observation()))
                    if chunk_index == 0 and viewer and not pending_actions.done():
                        viewer.draw(f"Target: {env.object_id}  |  {device.upper()}"
                                    "\nComputing ACT actions...   M: reset   Q: quit")
                        time.sleep(0.01)
                        continue
                    if chunk_index == 0:
                        action_chunk = (pending_actions.result() if viewer
                                        else inference.predict(inference.prepare(env.observation())))
                        pending_actions = None
                        queries += 1
                    action = inference.action_at(action_chunk, chunk_index)
                    env.step(action)
                    metrics = env.metrics()
                    stable_steps = stable_steps + 1 if metrics["success"] else 0
                    steps += 1
                    success = stable_steps >= 5 and tray_contact()
                    if success or steps >= args.max_steps:
                        result = dict(metrics, success=success, tray_floor_contact=success,
                                      stable_steps=stable_steps, steps=steps, policy_queries=queries,
                                      seed=seed, device=device,
                                      start_xy=env.initial[env.object_id][:2].tolist(),
                                      elapsed_s=round(time.perf_counter() - started, 2))
                        print(json.dumps(result), flush=True)
                        if viewer is None or args.once:
                            break
                        message = "Placed in tray" if success else "Trial ended without a successful placement"
                        return_from = env.state()
                        return_started = tick

                if viewer:
                    status = f"Target: {env.object_id}  |  {device.upper()}"
                    if placing:
                        status += "\nDrag an object to select and move it. Enter: grasp"
                        status += "\nArrows: nudge   R: replay   M: reset scene   1-5: cameras   Q: quit"
                        if message:
                            status += "\nLast trial: " + message
                    elif return_from is not None:
                        status += "\n" + message + "  |  Returning to start..."
                    else:
                        status += f"\n{'Paused' if paused else 'Running ACT'}  |  Step {steps} / {args.max_steps}"
                        status += "\nP: pause/resume   M: reset scene   1-5: cameras   Q: quit"
                    viewer.draw(status)
                    time.sleep(max(0, 0.05 - (time.perf_counter() - tick)))
    finally:
        if worker:
            worker.shutdown(cancel_futures=True)
        env.close()
        if viewer:
            viewer.close()


if __name__ == "__main__":
    main()
