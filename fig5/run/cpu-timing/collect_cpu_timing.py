"""Task #189 (Ke 798909e0): collect the CPU timing series into one JSON for plotting (run on Grace).

Water: canonical PySCF DF-CCSD with pytblis (ref_tblis_N.sbatch, conv 1e-9, per-line timestamps) and BUG-CCSD on
the NumPy/BLAS path (bug_ccsd_cpu.sbatch, pytc d5a8bab, tau 3e-3).  Canonical matched stop = first cycle where
BUG's rule |dE| < tau^2 |E| holds for three consecutive cycles; its wall time is read from the timestamps.
Benzene PD (CP dimer basis): canonical IE error after each cycle (dimer + A + B, cumulative wall) and the BUG
loose-tau points (bug_loose_ie.sbatch).
"""
import glob
import json
import re
import sys

H = 627.5094740631
C181 = "/vast/palmer/scratch/zhu/kl2252/c181probe/"
C189 = "/vast/palmer/scratch/zhu/kl2252/c189speed/"


def cycles(log):
    rows = []
    for line in open(log, errors="ignore"):
        m = re.search(r"(?:(\d+\.\d+) )?cycle = (\d+)\s+E_corr\(RCCSD\) = (\S+)\s+dE = (\S+)", line)
        if m:
            rows.append((float(m[1]) if m[1] else None, int(m[2]), float(m[3]), float(m[4])))
    return rows


def times(rows, wall):
    if rows[0][0] is None:  # no timestamps: uniform cycle cost
        return [wall * (k + 1) / len(rows) for k in range(len(rows))], "uniform-cycle estimate"
    return [wall - (rows[-1][0] - r[0]) for r in rows], "timestamps"


def canonical_series(files, einsum):
    """IE error after each canonical cycle (dimer + A + B, cumulative wall) against the converged IE."""
    rec = {s: json.load(open(C189 + f + ".json")) for s, f in files.items()}
    rows = {s: cycles(C189 + f + ".log") for s, f in files.items()}
    tc = {s: times(rows[s], rec[s]["wall_ccsd_s"]) for s in rows}
    ie = (rec["dimer"]["e_ccsd"] - rec["A"]["e_ccsd"] - rec["B"]["e_ccsd"]) * H
    n = min(len(r) for r in rows.values())
    return {"ie_ref_kcal": ie,
            "t_s": [sum(tc[s][0][k] for s in rows) for k in range(n)],
            "ie_err_kcal": [(rows["dimer"][k][2] - rows["A"][k][2] - rows["B"][k][2]) * H - ie for k in range(n)],
            "wall_full_s": sum(r["wall_ccsd_s"] for r in rec.values()),
            "timing": {s: tc[s][1] for s in rows}, "jobs": files, "einsum": einsum,
            "systems": {s: {"wall_s": rec[s]["wall_ccsd_s"], "e_ccsd": rec[s]["e_ccsd"], "t_s": tc[s][0],
                            "e": [r[2] for r in rows[s]], "dE": [r[3] for r in rows[s]]} for s in rows}}


def main():
    out = {"water": [], "benzene_canonical": {}, "benzene_bug": [], "sources": {}}
    for N in (5, 10, 15, 20, 25, 30):
        row = {"N": N}
        for f in glob.glob(C181 + f"pyscf_ref_tzvp_water_{N}_tblis_616865*.json"):
            c = json.load(open(f))
            if "wall_ccsd_s" not in c:
                continue
            jid = f.rsplit("_", 1)[1][:-5]
            rows = cycles(C181 + f"ref{N}_{jid}.log")
            t, how = times(rows, c["wall_ccsd_s"])
            tol = 9e-6 * abs(rows[-1][2])
            k = next(k for k in range(2, len(rows)) if all(abs(r[3]) < tol for r in rows[k - 2:k + 1]))
            row.update(can_full_s=c["wall_ccsd_s"], can_cycles=len(rows), can_matched_cycle=rows[k][1],
                       can_matched_s=t[k], can_e=c["e_corr"], can_job=jid)
        for f in glob.glob(C189 + f"bug_{N}_617248*/water_{N}.json"):
            b = json.load(open(f))
            row.update(bug_s=b["wall_solver_s"], bug_its=len(b["diag"]["e_hist"]), bug_rank=b["diag"].get("final_rank"),
                       bug_e=b["e_corr"], bug_job=f.split("/")[-2].split("_")[-1], bug_host_blas=b.get("host_blas"))
        out["water"].append(row)

    can_files = {
        "aug-cc-pVDZ": {"dimer": "canon_ccsd_s22_11_dimer.61686606", "A": "canon_ccsd_s22_11_A.61686607",
                        "B": "canon_ccsd_s22_11_B.61686608"},
        "aug-cc-pVTZ": {"dimer": "canon_t_atz_dimer.61513147", "A": "canon_ccsd_s22_11_A_aug-cc-pvtz.61686609",
                        "B": "canon_ccsd_s22_11_B_aug-cc-pvtz.61686610"},
    }
    can_tblis = {           # same systems rerun with pytblis (canon_ccsd_tblis.sbatch, FOUND_TBLIS=True in each log; the
        "aug-cc-pVDZ": {s: f"canon_ccsd_tblis_s22_11_{s}.6173160{i}" for i, s in ((3, "dimer"), (4, "A"), (5, "B"))},
        "aug-cc-pVTZ": {s: f"canon_ccsd_tblis_s22_11_{s}_aug-cc-pvtz.6173160{i}" for i, s in ((6, "dimer"), (7, "A"),
                                                                                           (8, "B"))},
    }                       # sitecustomize ImportError in the .out comes from the system-python tstamp.py pipe, not the job)
    for basis, files in can_files.items():
        out["benzene_canonical"][basis] = canonical_series(files, "PySCF default (no pytblis)")
    out["benzene_canonical_tblis"] = {basis: canonical_series(files, "pytblis") for basis, files in can_tblis.items()}
    ref = {basis: v["ie_ref_kcal"] for basis, v in out["benzene_canonical"].items()}
    for tag, basis in (("adz", "aug-cc-pVDZ"), ("atz", "aug-cc-pVTZ"), ("aqz", "aug-cc-pVQZ")):
        for tau in ("0.01", "0.003"):
            fs = glob.glob(C189 + f"loose_{tag}_*/bug_s22_11_*_{tag}_tau{tau}.json")
            d = {f.split("bug_s22_11_")[1].split("_")[0]: json.load(open(f)) for f in fs}
            pt = {"basis": basis, "tau": float(tau), "wall_s": {s: x["wall_ccsd_s"] for s, x in d.items()},
                  "rank": {s: x.get("rank") for s, x in d.items()}, "job": fs[0].split("/")[-2] if fs else None}
            if len(d) == 3 and basis in ref:
                pt["ie_err_kcal"] = (d["dimer"]["e_ccsd"] - d["A"]["e_ccsd"] - d["B"]["e_ccsd"]) * H - ref[basis]
            out["benzene_bug"].append(pt)
    json.dump(out, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
