"""C6 / E6: Offline FSAA-LS vs GA vs SA solver comparison (K=500, K_final=1000 OOS) and K sensitivity."""
from __future__ import annotations

import argparse
import time
import pandas as pd

from sim.solver import SAAObjectiveEvaluator, check_feasibility_set, solve_fsaa_ls, solve_genetic_algorithm, solve_simulated_annealing
from experiments._common import parse_seeds


def main() -> None:
    ap = argparse.ArgumentParser(description="Run offline FSAA-LS / GA / SA solver comparison.")
    ap.add_argument("--seeds", default="2000-2004")
    ap.add_argument("--K", type=int, default=500)
    ap.add_argument("--K-final", type=int, default=1000)
    ap.add_argument("--max-evals", type=int, default=600)
    args = ap.parse_args()
    spec = check_feasibility_set(Ns=100, T_slot_ms=1.0, Delta_AoI_ms=20.0, N_veh=60, M_min_override=70)
    rows = []
    for s in parse_seeds(args.seeds):
        ev_in = SAAObjectiveEvaluator(Ns=100, N_veh=60, K=args.K, seed=s)
        ev_oos = SAAObjectiveEvaluator(Ns=100, N_veh=60, K=args.K_final, seed=s + 50000)
        for name, fn in [
            ("FSAA-LS", lambda: solve_fsaa_ls(ev_in, spec, seed=s, n_start=10, max_evals=args.max_evals)),
            ("GA", lambda: solve_genetic_algorithm(ev_in, spec, seed=s, max_evals=args.max_evals)),
            ("SA", lambda: solve_simulated_annealing(ev_in, spec, seed=s, max_evals=args.max_evals)),
        ]:
            t0 = time.perf_counter()
            res = fn()
            wc = time.perf_counter() - t0
            oos = ev_oos.evaluate(res["best_x"])
            rows.append({"method": name, "seed": s, "Q": int(res["Q"]), "n_evals": int(res["n_evals"]), "wall_s": wc, "oos_J": float(oos["J_norm"])})
    print(pd.DataFrame(rows).groupby("method")[["n_evals", "wall_s", "oos_J"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
