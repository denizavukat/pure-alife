"""
run_multiseed.py — re-run the headline MGCF experiments with many seeds and summarise them.

Each (experiment, seed) pair is one independent task. Results are written per task to
    outputs/multiseed/raw/<experiment>/seed_XXX.json
so the run can be stopped and resumed: finished tasks are skipped.
At the end the script writes, per experiment and in total,
    outputs/multiseed/<experiment>_raw.csv       one row per (seed, condition, metric)
    outputs/multiseed/<experiment>_summary.csv   n, mean, sd, 95% CI per (condition, metric)
    outputs/multiseed/summary_all.csv

seed = 0 reproduces the original notebook run of each experiment.

Usage (from this folder):
    python run_multiseed.py --list
    python run_multiseed.py --seeds 20 --jobs 8                 # everything
    python run_multiseed.py --only T2_8b_recall T3_D2_abundance --seeds 5
    python run_multiseed.py --summarise                          # rebuild CSVs only
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")          # one core per worker
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse, json, math, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "multiseed"))

OUT = os.path.join(HERE, "outputs", "multiseed")
RAW = os.path.join(OUT, "raw")

# Rough cost per seed on one core (minutes), measured with --seeds 1; used only to order tasks.
COST = {"T2_8d_horizon": 30, "T3_D4_norm_generations": 30, "T3_D5_where_hierarchy": 15,
        "T3_D1_dependence": 8, "T3_D2_abundance": 8, "T3_D6_needs_typeII": 8, "T3_D3_colony_signal": 8,
        "T2_8c_conflict": 6, "T2_8c_extinction": 4}


def registry():
    import exp_type1, exp_type2, exp_type3
    reg = {}
    for m in (exp_type1, exp_type2, exp_type3):
        reg.update(m.EXPERIMENTS)
    return reg


def _task(name, seed):
    import numpy as np
    fn = registry()[name]
    t0 = time.time()
    rows = fn(seed)
    for r in rows:
        v = r["value"]
        r["value"] = None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)
    path = os.path.join(RAW, name, f"seed_{seed:03d}.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(dict(experiment=name, seed=seed, seconds=time.time() - t0, rows=rows), f, indent=1)
    os.replace(tmp, path)
    return name, seed, time.time() - t0


# ---------------------------------------------------------------- statistics
# two-sided 95% Student t critical values; df > 30 uses the normal value
_T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
         10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110,
         18: 2.101, 19: 2.093, 20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
         26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042}


def summarise():
    import pandas as pd
    if not os.path.isdir(RAW):
        print("No results yet."); return None
    allsum = []
    for name in sorted(os.listdir(RAW)):
        recs = []
        d = os.path.join(RAW, name)
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(".json"): continue
            j = json.load(open(os.path.join(d, fn)))
            for r in j["rows"]:
                recs.append(dict(experiment=name, seed=j["seed"], **r))
        if not recs: continue
        raw = pd.DataFrame(recs)
        raw.to_csv(os.path.join(OUT, f"{name}_raw.csv"), index=False)
        g = raw.groupby(["experiment", "cond", "metric"], sort=False)["value"]
        s = g.agg(n="count", mean="mean", sd="std", median="median", min="min", max="max").reset_index()
        s["n_seeds"] = g.size().values
        s["sem"] = s["sd"] / s["n"].pow(0.5)
        tcrit = s["n"].map(lambda n: _T975.get(int(n) - 1, 1.96) if n > 1 else float("nan"))
        s["ci95_lo"] = s["mean"] - tcrit * s["sem"]
        s["ci95_hi"] = s["mean"] + tcrit * s["sem"]
        s.to_csv(os.path.join(OUT, f"{name}_summary.csv"), index=False)
        allsum.append(s)
    if not allsum:
        return None
    out = pd.concat(allsum, ignore_index=True)
    out.to_csv(os.path.join(OUT, "summary_all.csv"), index=False)
    print(f"Summary written: {os.path.join(OUT, 'summary_all.csv')}  ({len(out)} rows)")
    return out


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=20, help="number of seeds: 0..S-1 (default 20)")
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--only", nargs="*", help="experiment names (see --list)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--summarise", action="store_true", help="only rebuild the summary CSVs")
    ap.add_argument("--force", action="store_true", help="re-run tasks that already have results")
    a = ap.parse_args()

    reg = registry()
    if a.list:
        for k, f in reg.items():
            print(f"{k:<26} {(f.__doc__ or '').strip().splitlines()[0]}")
        return
    if a.summarise:
        summarise(); return

    names = a.only or list(reg)
    bad = [n for n in names if n not in reg]
    if bad:
        sys.exit(f"Unknown experiment(s): {bad}. Use --list.")
    seeds = range(a.seed_start, a.seed_start + a.seeds)
    tasks = [(n, s) for n in names for s in seeds
             if a.force or not os.path.exists(os.path.join(RAW, n, f"seed_{s:03d}.json"))]
    tasks.sort(key=lambda t: -COST.get(t[0], 1))          # longest first: better packing
    done_before = len(names) * len(seeds) - len(tasks)
    print(f"{len(tasks)} tasks to run ({done_before} already done), {a.jobs} workers.")
    os.makedirs(RAW, exist_ok=True)

    t0, failed = time.time(), []
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        futs = {ex.submit(_task, n, s): (n, s) for n, s in tasks}
        for i, fu in enumerate(as_completed(futs), 1):
            n, s = futs[fu]
            try:
                _, _, sec = fu.result()
                print(f"[{i}/{len(tasks)}] {n} seed={s}  {sec/60:5.1f} min   (elapsed {(time.time()-t0)/60:5.1f} min)", flush=True)
            except Exception:
                failed.append((n, s))
                print(f"[{i}/{len(tasks)}] {n} seed={s}  FAILED\n{traceback.format_exc()}", flush=True)
    summarise()
    if failed:
        print(f"{len(failed)} task(s) failed: {failed}")
        sys.exit(1)


if __name__ == "__main__":
    main()
