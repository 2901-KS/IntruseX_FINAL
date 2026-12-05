from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

"""Stream the exact Ryu LRBH CSV into the RED-SDS API.

Box C metadata (timestamp/t_rel/poll_index) is forwarded alongside the 10
behavioural features so the server can build behaviour-aware sessions rather than
merely appending rows to a node-level counter.

Usage:
  python scripts/stream_ryu.py --csv data/raw/dataset_all.csv
"""
import argparse
import time
import requests
import pandas as pd
from data.schema import FEATURES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8000/predict_ryu")
    ap.add_argument("--history", type=int, default=32)
    ap.add_argument("--sleep", type=float, default=0.05)
    a = ap.parse_args()

    df = pd.read_csv(a.csv).sort_values(["run_id", "node_id", "t_rel"])
    for (run, node), g in df.groupby(["run_id", "node_id"], sort=False):
        hist = []
        for poll_index, (_, r) in enumerate(g.iterrows(), start=1):
            row = {f: float(r[f]) for f in FEATURES}
            row.update({
                "timestamp": str(r["timestamp"]) if "timestamp" in r else None,
                "t_rel": float(r["t_rel"]),
                "poll_index": poll_index,
                "run_id": str(run),
                "node_id": str(node),
            })
            hist.append(row)
            h = hist[-a.history:]
            payload = {
                "history": h,
                "node_id": str(node),
                "session_id": f"{run}:{node}",
                "poll_index": poll_index,
            }
            out = requests.post(a.url, json=payload, timeout=10)
            out.raise_for_status()
            result = out.json()
            session = result["session"]
            print(
                node,
                r.t_rel,
                result["stage_name"],
                f"conf={result['confidence']:.3f}",
                f"session={session['session_id']}",
                f"len={session['episode_length']}",
                f"mode={session['single_multi_stage']}",
                f"anomalies={len(session['anomaly_flags'])}",
            )
            time.sleep(a.sleep)


if __name__ == "__main__":
    main()
