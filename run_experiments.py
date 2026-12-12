"""Запуск экспериментов: python run_experiments.py [configs/exp1_stable.yaml ...]"""
import json
import sys
import time

import numpy as np
import pandas as pd

from sim.common import load_config, run
from sim.kademlia import Kademlia
from sim.pingpong import PingPong

ALGOS = {"kademlia": Kademlia, "pingpong": PingPong}


def main(paths):
    for path in paths:
        cfg = load_config(path)
        for key, cls in ALGOS.items():
            t0 = time.time()
            records, maint, alive, summary = run(cfg, cls)
            df = pd.DataFrame(records)
            tag = f"{cfg['name']}_{key}"
            df.to_csv(f"results/{tag}_lookups.csv", index=False)
            pd.DataFrame({"t": np.arange(len(maint)), "maint_msgs": maint, "alive": alive}).to_csv(
                f"results/{tag}_timeline.csv", index=False)
            with open(f"results/{tag}_summary.json", "w") as f:
                json.dump(summary, f)
            ok = df[df.success]
            print(f"{tag}: {time.time()-t0:.0f}s, success={df.success.mean():.4f}, "
                  f"hops={ok.hops.mean():.2f}, lat={ok.latency.mean()*1000:.1f}ms, "
                  f"msgs={ok.msgs.mean():.1f}, state={np.mean(summary['state_size']):.1f}, "
                  f"maint/node/s={maint.sum()/alive.sum():.3f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["configs/exp1_stable.yaml", "configs/exp2_churn.yaml", "configs/exp3_mass.yaml"])
