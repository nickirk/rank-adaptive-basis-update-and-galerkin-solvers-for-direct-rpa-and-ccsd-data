"""Counterpoise energy errors from the archived benzene amplitudes.

The conventional (T) rows use canonical denominators on rebuilt BUG t1/t2.
The older benzene-dimer.json stores projected BUG-(T), not conventional (T).
Only complete dimer/ghost-monomer triplets are used; missing triplets fail.
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "benzene-dimer.json"
UNPROJECTED = ROOT / "data" / "benzene-dimer-unprojected-t.json"
KCAL = 627.5094740631
SYS = {"PD": "s22_11", "T-shaped": "s22_20"}
BAS = {"aug-cc-pVDZ": "", "aug-cc-pVTZ": "@aug-cc-pvtz"}
NOV = {"aug-cc-pVDZ": 30 * 342, "aug-cc-pVTZ": 30 * 786}
D = json.loads(DATA.read_text())
U = json.loads(UNPROJECTED.read_text())
UN = {(r["system"], r["tau"]): r for r in U["rows"]}
assert len(UN) == len(U["rows"]), "Duplicate unprojected row"
# The driver independently re-evaluated the CCSD energy after reconstruction.
assert max(abs(r["e_ccsd_receipt"] - r["e_ccsd_from_rebuilt_amps"])
           for r in U["rows"]) < 1e-8


def ie(get):
    return KCAL * (get("dimer") - get("A") - get("B"))


def reference(conf, basis, energy):
    return ie(lambda part: D["canonical"][f"{SYS[conf]}_{part}{BAS[basis]}"][energy])


def projected_rows(conf, basis):
    """Prefer projected evaluations on the conventional amplitude sets.

    Replace a triplet only when every part has a new matched evaluation or
    already uses the identical archived amplitudes. Keep unmatched triplets
    intact and report their status for the comparison figure's provenance.
    """
    pts = sorted(D["bug"][f"{conf} {basis}"], key=lambda p: -p["tau"])
    for p in pts:
        rows = {part: UN.get((f"{SYS[conf]}_{part}{BAS[basis]}", p["tau"]))
                for part in ("dimer", "A", "B")}
        matched = all(r is not None and
                      ("e_t_projected_same_amplitudes" in r or
                       r["same_amplitudes_as_benzene_dimer_json"] is True)
                      for r in rows.values())
        if matched:
            p = dict(p)
            for part, r in rows.items():
                if "e_t_projected_same_amplitudes" in r:
                    p[part] = dict(e_t=r["e_t_projected_same_amplitudes"],
                                   e_ccsd=r["e_ccsd_receipt"], rank=r["rank"],
                                   receipt=r["projected_t_source"])
        yield p, matched


def projected_series(conf, basis):
    pts = [p for p, _ in projected_rows(conf, basis)]
    tau = np.array([p["tau"] for p in pts])
    dc = np.array([ie(lambda part, p=p: p[part]["e_ccsd"]) for p in pts]) - reference(conf, basis, "e_ccsd")
    dt = np.array([ie(lambda part, p=p: p[part]["e_t"]) for p in pts]) - reference(conf, basis, "e_t")
    pct = np.array([100 * p["dimer"]["rank"] / NOV[basis] for p in pts])
    return tau, dc, dt, pct


def unprojected_series(conf, basis):
    sy, sfx = SYS[conf], BAS[basis]
    tau = np.array(sorted({t for s, t in UN if s == f"{sy}_dimer{sfx}"}, reverse=True))
    triplets = [{part: UN[(f"{sy}_{part}{sfx}", t)] for part in ("dimer", "A", "B")} for t in tau]
    dc = np.array([ie(lambda part, r=r: r[part]["e_ccsd_receipt"]) for r in triplets]) - reference(conf, basis, "e_ccsd")
    dt = np.array([ie(lambda part, r=r: r[part]["e_t_unprojected"]) for r in triplets]) - reference(conf, basis, "e_t")
    pct = np.array([100 * r["dimer"]["rank"] / NOV[basis] for r in triplets])
    return tau, dc, dt, pct



def ccsd_series(conf, basis):
    """Retain archived CCSD thresholds; prefer the rebuilt-run receipts.

    At thresholds shown in the conventional CCSD(T) panel both panels use
    identical amplitudes. In particular, the T-shaped/aVDZ reruns replace
    the older CCSD receipts, rather than mixing their energies with new (T).
    """
    old = projected_series(conf, basis)
    new = unprojected_series(conf, basis)
    pts = {t: (dc, pct) for t, dc, pct in zip(old[0], old[1], old[3])}
    pts.update({t: (dc, pct) for t, dc, pct in zip(new[0], new[1], new[3])})
    tau = np.array(sorted(pts, reverse=True))
    return tau, np.array([pts[t][0] for t in tau]), np.array([pts[t][1] for t in tau])
