"""Five balanced object shards, merged with the official LeRobot v3 utility."""
import hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import numpy as np

import argparse
p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--root",required=True,type=Path)
p.add_argument("--repo-id",default="pepijn223/odsc-so101-pick-place")
p.add_argument("--workers",type=int,default=2,help="Maximum simultaneous recorder processes")
a=p.parse_args()
if a.workers<1:p.error("--workers must be positive")
source=Path(__file__).resolve().parents[1]
destination=a.root.resolve();ROOT=destination.parent
parts=destination.with_name(destination.name+"-parts")
if destination.exists() or parts.exists():raise FileExistsError("Choose a fresh output folder.")
parts.mkdir(parents=True);(parts/"logs").mkdir()

task=json.loads((source/"task-v6.json").read_text());started=time.time()
env=os.environ.copy();env.update(OMP_NUM_THREADS="2",LP_NUM_THREADS="2",PYTHONDONTWRITEBYTECODE="1")
if sys.platform.startswith("linux") and Path("/usr/share/glvnd/egl_vendor.d/50_mesa.json").exists():
    env.setdefault("MUJOCO_GL","egl")
    env.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES","/usr/share/glvnd/egl_vendor.d/50_mesa.json")
jobs=[("bottle",layout) for layout in "ABCDE"]+[(obj["id"],"ABCDE") for obj in task["objects"] if obj["id"]!="bottle"]
def record(job):
    key,layouts=job;name=key+("-"+layouts if key=="bottle" else "")
    part=parts/name;repo=a.repo_id+"-part-"+name
    print("START",name,flush=True)
    with (parts/"logs"/("collect-"+name+".log")).open("w") as log:
        subprocess.run([sys.executable,"-u",str(source/"collect.py"),"--root",str(part),"--repo-id",repo,"--object",key,"--layouts",layouts],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    print("SHARD",name,"complete",flush=True)
    return part,repo
with ThreadPoolExecutor(max_workers=a.workers) as pool:
    processes=list(pool.map(record,jobs))
from lerobot.datasets.aggregate import aggregate_datasets
aggregate_datasets([p[1] for p in processes],a.repo_id,roots=[p[0] for p in processes],aggr_root=destination,concatenate_videos=False,concatenate_data=False)
attempts=[];offset=0
for part,_ in processes:
    report=json.loads((part/"collection_report.json").read_text())
    for attempt in report["attempts"]:
        if attempt["episode_index"] is not None:attempt["episode_index"]+=offset
        attempts.append(attempt)
    offset+=report["successful_episodes"]
accepted=[a for a in attempts if a["episode_index"] is not None]
balance=Counter((a["object"],a["layout"]) for a in accepted)
assert offset==250 and len(balance)==25 and set(balance.values())=={10}
assert len({a["seed"] for a in attempts})==len(attempts)
snapshot=destination/"collection_source";snapshot.mkdir()
for name in ["kitting_environment.py","render_backend.py","collect.py","task-v6.json","assets","tools","LICENSE","THIRD_PARTY.md"]:
    src=source/name;dst=snapshot/name
    if src.is_dir():shutil.copytree(src,dst,ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
    else:shutil.copyfile(src,dst)

hashes={str(f.relative_to(snapshot)):hashlib.sha256(f.read_bytes()).hexdigest() for f in snapshot.rglob("*") if f.is_file()}
(destination/"source_hashes.json").write_text(json.dumps(hashes,indent=2))
import pandas as pd
trajectories={}
for p in sorted((destination/"data").rglob("*.parquet")):
    data=pd.read_parquet(p)
    for ep,group in data.groupby("episode_index"):
        trajectories[int(ep)]=hashlib.sha256(np.stack(group["action"]).astype(np.float32).tobytes()).hexdigest()
assert len(trajectories)==len(set(trajectories.values()))==250
assert all(trajectories[a["episode_index"]]==a["action_sha256"] for a in accepted)
(destination/"trajectory_hashes.json").write_text(json.dumps(trajectories,indent=2))
(destination/"collection_report.json").write_text(json.dumps({"successful_episodes":offset,"total_attempts":len(attempts),"collection_seconds":time.time()-started,"balance":{f"{k[0]}/{k[1]}":v for k,v in balance.items()},"attempts":attempts},indent=2))
print("MERGED",offset,len(attempts),time.time()-started,flush=True)
