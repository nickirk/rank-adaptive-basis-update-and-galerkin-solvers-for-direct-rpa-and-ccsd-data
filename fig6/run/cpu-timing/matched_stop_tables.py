"""Task #189 (Ke 5f57f795): matched-stop CPU timing tables for the data repo (run on Grace, in c189speed).

Matched stop: canonical PySCF DF-CCSD is stopped at the first cycle that passes BUG's own rule, |dE| < tau^2 |E|
on three consecutive cycles, and its wall time at that cycle is read from the per-line Unix timestamps of the log
(tstamp.py).  For the benzene interaction energy each of dimer, A and B stops at its own matched cycle and the
three times are added.  BUG times are the solver calls (wall_solver_s / wall_ccsd_s).  All runs: one Grace pi_zhu
node, 2 x 24-core Xeon Gold 6442Y, 48 threads, 480 GB.
Writes ccsd_water_matched.json and benzene_matched.json (stdout: summary)."""
import glob
import json

from collect_cpu_timing import C181, C189, H, cycles, times

WATER_TAU = 3e-3


def matched(rows, t, tau):
    k = next(k for k in range(2, len(rows)) if all(abs(r[3]) < tau ** 2 * abs(r[2]) for r in rows[k - 2:k + 1]))
    return rows[k][1], t[k]


water = []
for N in (5, 10, 15, 20, 25, 30):
    c_f = [f for f in glob.glob(C181 + f"pyscf_ref_tzvp_water_{N}_tblis_616865*.json")
           if "wall_ccsd_s" in json.load(open(f))]
    b_f = glob.glob(C189 + f"bug_{N}_617248*/water_{N}.json")
    if not (c_f and b_f):
        continue
    c, b = json.load(open(c_f[0])), json.load(open(b_f[0]))
    jid = c_f[0].rsplit("_", 1)[1][:-5]
    rows = cycles(C181 + f"ref{N}_{jid}.log")
    t, how = times(rows, c["wall_ccsd_s"])
    cyc, t_m = matched(rows, t, WATER_TAU)
    water.append(dict(n_water=N, canonical_matched_cycle=cyc, canonical_matched_s=t_m,
                      canonical_full_s=c["wall_ccsd_s"], canonical_cycles=len(rows), canonical_e_corr=c["e_corr"],
                      canonical_job=f"Grace {jid}", canonical_timing=how,
                      bug_s=b["wall_solver_s"], bug_iterations=len(b["diag"]["e_hist"]),
                      bug_rank=b["diag"].get("final_rank"), bug_e_corr=b["e_corr"],
                      bug_job="Grace " + b_f[0].split("/")[-2].split("_")[-1],
                      ratio_bug_over_canonical=b["wall_solver_s"] / t_m))
json.dump(dict(
    description="CPU timing at matched stopping, Hohenstein-Martinez water clusters, TZVP (as the CCSD water benchmark), "
                "BUG-CCSD tau = 3e-3 on the NumPy/BLAS host path (pytc d5a8bab) vs canonical PySCF 2.11.0 DF-RCCSD with "
                "pytblis einsum (conv 1e-9). canonical_matched_s = canonical wall time at the first cycle passing BUG's "
                "stopping rule |dE| < tau^2|E| on three consecutive cycles (log timestamps); bug_s = BUG solver call. "
                "One Grace node, 2 x 24-core Xeon Gold 6442Y, 48 threads, 480 GB; SCF excluded.",
    tau=WATER_TAU, rows=water), open("ccsd_water_matched.json", "w"), indent=1)

ben_can = {
    "aug-cc-pVDZ": ({s: f"canon_ccsd_tblis_s22_11_{s}.6173160{i}" for i, s in ((3, "dimer"), (4, "A"), (5, "B"))},
                    "pytblis"),
    "aug-cc-pVTZ": ({s: f"canon_ccsd_tblis_s22_11_{s}_aug-cc-pvtz.6173160{i}" for i, s in ((6, "dimer"), (7, "A"),
                                                                                         (8, "B"))}, "pytblis"),
    "aug-cc-pVQZ": ({"dimer": "canon_ccsd_aug-cc-pvqz_dimer.61559335", "A": "canon_ccsd_s22_11_A_aug-cc-pvqz.61686611",
                     "B": "canon_ccsd_s22_11_B_aug-cc-pvqz.61686612"}, "PySCF default einsum (no pytblis)"),
}
tags = {"aug-cc-pVDZ": "adz", "aug-cc-pVTZ": "atz", "aug-cc-pVQZ": "aqz"}
benzene = []
for basis, (files, einsum) in ben_can.items():
    rec = {s: json.load(open(C189 + f + ".json")) for s, f in files.items()}
    rows = {s: cycles(C189 + f + ".log") for s, f in files.items()}
    tc = {s: times(rows[s], rec[s]["wall_ccsd_s"]) for s in rows}
    ie_ref = (rec["dimer"]["e_ccsd"] - rec["A"]["e_ccsd"] - rec["B"]["e_ccsd"]) * H
    for tau in (1e-2, 3e-3):
        m = {s: matched(rows[s], tc[s][0], tau) for s in rows}
        ie_can = sum((1 if s == "dimer" else -1) * rows[s][m[s][0] - 1][2] for s in rows) * H - ie_ref
        fs = glob.glob(C189 + f"loose_{tags[basis]}_*/bug_s22_11_*_{tags[basis]}_tau{tau:g}.json")
        d = {f.split("bug_s22_11_")[1].split("_")[0]: json.load(open(f)) for f in fs}
        bug_s = sum(x["wall_ccsd_s"] for x in d.values())
        t_m = sum(v[1] for v in m.values())
        benzene.append(dict(
            basis=basis, tau=tau, canonical_matched_cycles={s: v[0] for s, v in m.items()}, canonical_matched_s=t_m,
            canonical_full_s=sum(r["wall_ccsd_s"] for r in rec.values()), canonical_einsum=einsum,
            canonical_jobs={s: "Grace " + f.rsplit(".", 1)[1] for s, f in files.items()},
            canonical_timing={s: tc[s][1] for s in rows},
            canonical_ie_err_at_matched_kcal=ie_can, ie_ref_ccsd_corr_kcal=ie_ref,
            bug_s=bug_s, bug_wall_s={s: x["wall_ccsd_s"] for s, x in d.items()},
            bug_rank={s: x.get("rank") for s, x in d.items()},
            bug_ie_err_kcal=(d["dimer"]["e_ccsd"] - d["A"]["e_ccsd"] - d["B"]["e_ccsd"]) * H - ie_ref,
            bug_job=fs[0].split("/")[-2], speedup_canonical_over_bug=t_m / bug_s))
json.dump(dict(
    description="CPU timing at matched stopping, PD benzene dimer (S22 #11) counterpoise interaction energy, CCSD, "
                "C 1s frozen. BUG-CCSD on the NumPy/BLAS host path (pytc d5a8bab, bug_loose_ie.sbatch) vs canonical "
                "PySCF 2.11.0 DF-RCCSD (conv 1e-9). Each of dimer, A, B stops at its own first cycle passing "
                "|dE| < tau^2|E| on three consecutive cycles; times added. IE errors are against the converged canonical "
                "CCSD correlation contribution to the IE (kcal/mol). canonical_timing 'uniform-cycle estimate' = log "
                "without timestamps (equal cost per cycle). One Grace node, 2 x 24-core Xeon Gold 6442Y, 48 threads, "
                "480 GB; SCF excluded.",
    rows=benzene), open("benzene_matched.json", "w"), indent=1)
for r in water:
    print("water", r["n_water"], round(r["canonical_matched_s"]), round(r["bug_s"]), round(r["ratio_bug_over_canonical"], 2))
for r in benzene:
    print(r["basis"], r["tau"], round(r["canonical_matched_s"]), round(r["bug_s"]), round(r["speedup_canonical_over_bug"], 1),
          round(r["bug_ie_err_kcal"], 4), round(r["canonical_ie_err_at_matched_kcal"], 4), r["canonical_timing"])
