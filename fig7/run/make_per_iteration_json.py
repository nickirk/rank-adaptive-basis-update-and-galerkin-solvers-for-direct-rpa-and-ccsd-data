"""Per-iteration record of the CPU BUG-CCSD water timing runs of Fig. 7(a) (tau = 3e-3, TZVP; the runs of
fig5/data/cpu-timing-matched-stop.json).

logs/water_N.log holds the iteration lines of the solver logs of those runs: iteration, rank, energy, residual and
elapsed solver time.  This script adds the time of one iteration at the final rank (the mean over the iterations run
entirely at the final rank) and the canonical time per cycle up to the shared stopping rule.

Run: python fig7/run/make_per_iteration_json.py  ->  fig7/data/water_cpu_per_iteration.json
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CPU = ROOT.parent / "fig5/data/cpu-timing-matched-stop.json"
REF = {r["n_water"]: r for r in json.loads(CPU.read_text())["rows"]}
out = {"description": __doc__, "rows": []}
for N in (5, 10, 15, 20, 25, 30):
    rows = [re.match(r"it (\d+) rank (\d+) E (\S+) res (\S+) t (\d+)s", line)
            for line in (HERE / f"logs/water_{N}.log").read_text().splitlines()]
    rows = [m for m in rows if m]
    c = REF[N]
    assert len(rows) == c["bug_iterations"]
    t = [float(m[5]) for m in rows]
    rank = [int(m[2]) for m in rows]
    dt = [t[0]] + [b - a for a, b in zip(t, t[1:])]
    first = rank.index(rank[-1])
    steady = dt[first + 1:]
    assert rank[-1] == c["bug_rank"] and len(steady) >= 5
    t_final = sum(steady) / len(steady)
    t_cycle = c["canonical_matched_s"] / c["canonical_matched_cycle"]
    out["rows"].append({
        "n_water": N, "bug_iterations": len(rows), "bug_rank_per_iteration": rank, "bug_s_per_iteration": dt,
        "bug_first_iteration_at_final_rank": first, "bug_iterations_at_final_rank": len(steady),
        "bug_s_per_iteration_at_final_rank": t_final, "bug_s_per_iteration_average": c["bug_s"] / len(rows),
        "canonical_matched_cycle": c["canonical_matched_cycle"], "canonical_s_per_cycle": t_cycle,
        "ratio_total": c["canonical_matched_s"] / c["bug_s"],
        "ratio_per_iteration_average": t_cycle / (c["bug_s"] / len(rows)),
        "ratio_per_iteration_at_final_rank": t_cycle / t_final})
(ROOT / "data/water_cpu_per_iteration.json").write_text(json.dumps(out, indent=1) + "\n")
for r in out["rows"]:
    print(r["n_water"], r["bug_iterations"], round(r["ratio_total"], 3), round(r["ratio_per_iteration_average"], 3),
          round(r["ratio_per_iteration_at_final_rank"], 3))
