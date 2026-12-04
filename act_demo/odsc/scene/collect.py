"""Collect ten successful, distinct, jittered trajectories per object/layout."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kitting_environment import Kitting, TASK, JOINTS


def collect(root, repo_id, object_id, repetitions=10, max_attempts_per_layout=100, layouts="ABCDE"):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.configs.video import RGBEncoderConfig

    root=Path(root)
    features={
        "observation.state":{"dtype":"float32","shape":(6,),"names":JOINTS},
        "action":{"dtype":"float32","shape":(6,),"names":JOINTS},
        **{f"observation.images.{c}":{"dtype":"video","shape":(384,384,3),
             "names":["height","width","channels"]} for c in ["top","wrist"]},
    }
    ds=LeRobotDataset.create(repo_id=repo_id,root=root,fps=20,features=features,
        robot_type="so101_mujoco",video_backend="pyav",streaming_encoding=True,
        encoder_threads=1,rgb_encoder=RGBEncoderConfig(vcodec="h264",crf=23,preset="fast"))
    env=Kitting();attempts=[];successes=0
    object_index=next(i for i,o in enumerate(TASK["objects"]) if o["id"]==object_id)
    try:
        for li,layout in enumerate(TASK["layouts"]):
            if layout["id"] not in layouts:continue
            accepted=0
            for attempt in range(max_attempts_per_layout):
                seed=10000+object_index*1000+li*100+attempt
                parameters=env.reset(object_id,layout["id"],seed,True)
                actions=[];hold=0
                # Cheap physics screening first. Rejected attempts remain in the report.
                for phase,action in env.expert():
                    action=np.asarray(action,dtype=np.float32)
                    actions.append(action.copy());env.step(action)
                    hold=hold+1 if env.metrics()["success"] else 0
                    if hold>=5:break
                result={"seed":seed,"reset_parameters":parameters,**env.metrics(),
                    "success":hold>=5,"success_hold_steps":hold,
                    "episode_index":None,"control_steps":len(actions)}
                if result["success"]:
                    env.reset(object_id,layout["id"],seed,True);replay_hold=0
                    for action in actions:
                        ds.add_frame({**env.observation(),"action":action,"task":TASK["task"]})
                        env.step(action)
                        replay_hold=replay_hold+1 if env.metrics()["success"] else 0
                    if replay_hold<5:
                        ds.clear_episode_buffer()
                        raise RuntimeError(f"Physics replay diverged: {object_id} {layout['id']} {seed}")
                    result.update(episode_index=successes,
                        action_sha256=hashlib.sha256(np.stack(actions).tobytes()).hexdigest())
                    ds.save_episode();successes+=1;accepted+=1
                attempts.append(result)
                (root/"collection_report.json").write_text(json.dumps({
                    "object":object_id,"successful_episodes":successes,
                    "target_per_layout":repetitions,"attempts":attempts},indent=2))
                print(json.dumps({"saved":successes,"layout_saved":accepted,**result}),flush=True)
                if accepted==repetitions:break
            if accepted!=repetitions:
                raise RuntimeError(f"Only {accepted}/{repetitions} for {object_id}/{layout['id']}")
    finally:
        env.close();ds.finalize()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True)
    p.add_argument("--repo-id",default="pepijn223/odsc-so101-pick-place")
    p.add_argument("--object",required=True,choices=[o["id"] for o in TASK["objects"]])
    p.add_argument("--repetitions",type=int,default=10)
    p.add_argument("--layouts",default="ABCDE")
    a=p.parse_args()
    collect(a.root,a.repo_id,a.object,a.repetitions,layouts=a.layouts)
