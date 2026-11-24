"""Add in-process peak memory to the matched-stop CPU timing data (Ke 68d52c83, 2026-11-24).

The existing canonical_peak_rss_gib / bug_peak_rss_gib are Slurm sacct MaxRSS values. For canonical PySCF they follow
the memory limit of the job and not the need of the calculation. This adds, per row, the peak resident set size that
each process recorded itself (peak_rss_gib in the run record) and the PySCF max_memory of the canonical run, and lists
the earlier canonical runs of 25 and 30 waters that used a lower limit (330 GB) and finished in the same time.

Usage: python add_process_peaks.py DATA_JSON CANONICAL_RECORD_DIR BUG_RECORD_DIR
  CANONICAL_RECORD_DIR holds pyscf_ref_tzvp_water_N_tblis_JOB.json, BUG_RECORD_DIR holds water_N.json."""
import json
import sys
from pathlib import Path

data_path, cdir, bdir = (Path(a) for a in sys.argv[1:4])
d = json.loads(data_path.read_text())
LOW_LIMIT_JOBS = {25: "61408455", 30: "61408454"}


def canonical(n, job):
    return json.loads((cdir / f"pyscf_ref_tzvp_water_{n}_tblis_{job}.json").read_text())


for r in d["rows"]:
    n = r["n_water"]
    c = canonical(n, r["canonical_job"].split()[-1])
    b = json.loads((bdir / f"water_{n}.json").read_text())
    assert abs(c["e_corr"] - r["canonical_e_corr"]) < 1e-10 and abs(b["e_corr"] - r["bug_e_corr"]) < 1e-10, n
    assert abs(c["wall_ccsd_s"] - r["canonical_full_s"]) < 1e-6 and abs(b["wall_solver_s"] - r["bug_s"]) < 1e-6, n
    r["canonical_process_peak_gib"] = c["peak_rss_gib"]
    r["canonical_max_memory_mb"] = c["max_memory_mb"]
    r["bug_process_peak_gib"] = b["peak_rss_gib"]
for r in d["bug_only_rows"]:
    b = json.loads((bdir / f"water_{r['n_water']}.json").read_text())
    assert abs(b["wall_solver_s"] - r["bug_s"]) < 1e-6 and abs(b["peak_rss_gib"] - r["bug_peak_rss_gib"]) < 1e-9
    r["bug_process_peak_gib"] = b["peak_rss_gib"]

full = {r["n_water"]: r["canonical_full_s"] for r in d["rows"]}
low = []
for n, job in sorted(LOW_LIMIT_JOBS.items()):
    c = canonical(n, job)
    low.append(dict(n_water=n, canonical_job=f"Grace {job}", canonical_max_memory_mb=c["max_memory_mb"],
                    canonical_process_peak_gib=c["peak_rss_gib"], canonical_full_s=c["wall_ccsd_s"],
                    canonical_e_corr=c["e_corr"], full_s_over_timing_run=c["wall_ccsd_s"] / full[n]))
d["canonical_low_limit_runs"] = low
d["canonical_low_limit_note"] = (
    "The same canonical solves (same script, node type and 480G allocation) with PySCF max_memory 330000 MB instead "
    "of 440000 MB. canonical_full_s is the wall time to full convergence (conv 1e-9) and is compared with "
    "canonical_full_s of the timing run of that size. The canonical 35-water run (Grace 61818275, max_memory "
    "330000 MB) was killed by Slurm for exceeding the allocation in its first CCSD iteration.")
d["peak_rss_note"] = (
    "canonical_peak_rss_gib and bug_peak_rss_gib = Slurm sacct MaxRSS of the .batch step (queried 2026-10-30); "
    "bug_peak_rss_gib on the 35-water row is the in-process peak and bug_peak_rss_gib_slurm the sacct value. "
    "canonical_process_peak_gib and bug_process_peak_gib = peak resident set size recorded by the process itself "
    "(peak_rss_gib of the run record). PySCF fills max_memory: the canonical values from 25 waters on depend on that "
    "limit, see canonical_low_limit_runs.")
data_path.write_text(json.dumps(d, indent=1) + "\n")
for r in d["rows"]:
    print(r["n_water"], round(r["canonical_process_peak_gib"], 1), round(r["bug_process_peak_gib"], 1))
for r in low:
    print("low limit", r["n_water"], round(r["canonical_process_peak_gib"], 1), round(r["full_s_over_timing_run"], 4))
