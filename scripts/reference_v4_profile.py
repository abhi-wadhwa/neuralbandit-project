"""Profile original reference settings without consuming reference-study seeds."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import yaml

from neuralbandit.config import resolve_configs
from neuralbandit.runner import execute_run

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--horizon", type=int, default=20000)
parser.add_argument("--methods", nargs="+", default=["nb2_original", "nb3", "banditron"])
parser.add_argument("--output", type=Path, default=ROOT / "runs/reference_v4_profile")
args = parser.parse_args()
config = yaml.safe_load((ROOT / "configs/reference.yaml").read_text())
config["experiment"] = "reference_v4_profile_only"
config["seeds"] = [9200]
config["horizon"] = args.horizon
config["reference_partial"] = True
config["environments"] = config["environments"][:1]
config["variants"] = [v for v in config["variants"] if v["label"] in args.methods]
path = ROOT / "configs/reference_v4_profile.yaml"
path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
results = []
for item in resolve_configs(path):
    start = perf_counter()
    result = execute_run(item, args.output, resume=True)
    elapsed = perf_counter() - start
    results.append(
        {"algorithm": item["agent"]["label"], "wall_seconds": elapsed, "summary": result}
    )
    print(
        json.dumps(
            {
                "algorithm": item["agent"]["label"],
                "wall_seconds": elapsed,
                "run_id": result.get("run_id"),
            }
        ),
        flush=True,
    )
out = ROOT / "artifacts/reference_v4_profile"
out.mkdir(parents=True, exist_ok=True)
(out / "profile.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
