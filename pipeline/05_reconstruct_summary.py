"""
Rebuild results/summary.csv from the per-grid output folders of step 3,
without rerunning the power flow.
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root
from config import SIM_DIR as RESULTS_DIR

split_of = {g: s for s, gs in json.loads((RESULTS_DIR / "splits.json").read_text())["grids"].items()
            for g in gs}

rows = []
for out in sorted(f for f in RESULTS_DIR.iterdir() if f.is_dir()):
    row = {"grid": out.name, "split": split_of.get(out.name)}
    try:
        p = pd.read_parquet(out / "profiles_p_mw.parquet")
        q = pd.read_parquet(out / "profiles_q_mvar.parquet")
        mask = pd.read_parquet(out / "observed_mask.parquet")
        assignment = pd.read_csv(out / "meter_assignment.csv")
        row.update(
            buses=len(pd.read_csv(out / "bus.csv", index_col=0)),
            lines=len(pd.read_csv(out / "line.csv", index_col=0)),
            loads=len(pd.read_csv(out / "load_bus.csv", index_col=0)),
            meters_reused=int(assignment.meter_id.duplicated().sum()),
            p_peak_mw=round(p.sum(axis=1).max(), 4),
            q_peak_mvar=round(q.sum(axis=1).max(), 4),
            gap_share_pct=round(100 * (1 - mask.to_numpy().mean()), 3),
        )
        p_slack = pd.read_parquet(out / "ts" / "res_ext_grid" / "p_mw.parquet").sum(axis=1)
        loss = p_slack.to_numpy() - p.sum(axis=1).to_numpy()
        row.update(p_slack_peak_mw=round(p_slack.max(), 4),
                   loss_share_pct=round(100 * loss.sum() / p.sum().sum(), 2))
        vm = pd.read_parquet(out / "ts" / "res_bus" / "vm_pu.parquet")
        row.update(v_min_pu=round(vm.min().min(), 4), v_max_pu=round(vm.max().max(), 4))
    except Exception as e:                       # missing or broken file: note it, keep going
        row["error"] = f"{type(e).__name__}: {e}"
    rows.append(row)

summary = pd.DataFrame(rows)
summary.to_csv(RESULTS_DIR / "summary.csv", index=False)
print(summary.to_string(index=False))