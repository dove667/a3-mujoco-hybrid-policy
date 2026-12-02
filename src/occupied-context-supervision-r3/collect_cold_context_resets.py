"""Collect all preregistered cold GPU resets before comparing frozen occupancy models."""
import argparse
import concurrent.futures
import json
from pathlib import Path
import shutil

from collect_capacity_resets import collect_group, write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lane",type=Path)
    args=parser.parse_args()
    plan=json.loads((args.lane/"plan.json").read_text())
    if (len(plan["seeds"])!=32 or len(set(plan["seeds"]))!=32 or len(plan["groups"])!=6
            or plan["expected"]!=192 or set(plan["seeds"])&set(plan["excluded_seeds"])):
        raise ValueError("Cold population changed")
    if (args.lane/"episodes.jsonl").exists():
        raise FileExistsError("Preserve previous collection")
    if shutil.disk_usage(args.lane).free<52*1024**3:
        raise RuntimeError("Admission requires52GiB free")
    rows=[]
    seeds=[("cold",seed) for seed in plan["seeds"]]
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
        jobs=[pool.submit(collect_group,group,seeds,args.lane) for group in plan["groups"]]
        for job in concurrent.futures.as_completed(jobs):
            rows.extend(job.result())
            (args.lane/"episodes.jsonl").write_text("".join(json.dumps(row)+"\n" for row in
                                                       sorted(rows,key=lambda r:(r["task"],r["seed"]))))
            report={"status":"complete" if len(rows)==192 else "running",
                    "received":len(rows),"expected":192,"complete":sum(r["status"]=="complete" for r in rows),
                    "reset_errors":sum(r["status"]!="complete" for r in rows),"native_samples_added":0}
            write_json(args.lane/"summary.json",report)
            print(json.dumps(report),flush=True)
    if len(rows)!=192:
        raise ValueError("Missing registered reset")


if __name__=="__main__":
    main()
