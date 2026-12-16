"""Run the whole pipeline in order.

    python scripts/run_all.py            # full run
    python scripts/run_all.py --quick    # smoke test, writes to quick_run/
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

STAGES = [
    ["pidetect.data.prepare"],
    ["pidetect.attacks.generate"],
    ["pidetect.data.indirect"],
    ["pidetect.training.classical", "--variant", "baseline"],
    ["pidetect.training.classical", "--variant", "hardened"],
    ["pidetect.training.transformer", "--variant", "baseline"],
    ["pidetect.training.transformer", "--variant", "hardened"],
    ["pidetect.evaluation.predict"],
    ["pidetect.evaluation.evaluate"],
    ["pidetect.evaluation.plots"],
    ["pidetect.evaluation.error_analysis"],
    ["pidetect.evaluation.latency"],
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    env = dict(os.environ, PYTHONUTF8="1")
    if parser.parse_args().quick:
        env["PIDETECT_CONFIG"] = "configs/quick.yaml"
    for stage in STAGES:
        print(f"\n=== {' '.join(stage)}", flush=True)
        subprocess.run([sys.executable, "-m", *stage], cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
