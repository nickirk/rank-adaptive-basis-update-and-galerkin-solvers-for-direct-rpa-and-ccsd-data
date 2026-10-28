"""(T) on the host from saved BUG-CCSD amplitudes (task #184), for ranks whose r^3 cores
do not fit in GPU memory.

  JAX_ENABLE_X64=1 python t_from_amps.py RECEIPT.json [--aug 0,0.25,0.5] [--stream]

--stream uses streamed_t (r^3 cores on the host, disk-backed under PYTC_HOST_SCRATCH; slabs to the
device) instead of blocked_t (two r^3 cores on the device).

RECEIPT.json is a bug_ccsd_t.py receipt with its RECEIPT.amps.npz beside it.  The SCF is
redone only to rebuild the DF object (checked against the receipt's e_rhf); the orbitals are the
saved ones, since MO phases and degenerate rotations are not reproducible across nodes.  For each
augmentation fraction f the (T) basis is U plus round(f*r) directions from (I-UU^T)B_ov
(bug_ccsd_t.augment_for_t); results go to e_t_aug[f] (f = 0 also sets e_t).
"""
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import jax
import numpy as np
from pyscf import lib, scf

from blocked_t import blocked_t
from streamed_t import stage_energy, streamed_t
from bug_ccsd_t import augment_for_t
from systems import df_rhf, molecule


def main(receipt, fracs):
    receipt = Path(receipt)
    rec = json.loads(receipt.read_text())
    amps = np.load(receipt.with_suffix(".amps.npz"))
    mol, frozen, _ = molecule(rec["system"], max_memory=int(0.3 * float(lib.param.MAX_MEMORY)))
    mf = df_rhf(mol, rec["system"])
    mf.conv_tol = 1e-10
    mf.kernel()
    drhf = abs(mf.e_tot - rec["e_rhf"])
    if drhf > 1e-8:
        raise RuntimeError(f"RHF differs from the receipt by {drhf:.2e}")
    if "mo_coeff" not in amps:
        raise RuntimeError("amplitudes saved without their orbitals; a fresh SCF's MO phases need not match")
    mf.mo_coeff, mf.mo_energy, mf.mo_occ = amps["mo_coeff"], amps["mo_energy"], amps["mo_occ"]
    U = np.asarray(amps["U"]).reshape(-1, amps["S"].size)
    rec.update(t_device=f"{jax.devices()[0].platform} (t_from_amps.py)", rhf_recheck=drhf)
    rec.setdefault("e_t_aug", {}); rec.setdefault("wall_t_aug_s", {})
    for f in fracs:
        k = int(round(f * U.shape[1]))
        t0 = time.perf_counter()
        Ut = augment_for_t(mf, U, frozen, k)
        am = SimpleNamespace(U=Ut, S=np.concatenate([amps["S"], np.zeros(Ut.shape[1] - U.shape[1])]), t1=amps["t1"])
        if STAGE in ("build", "cycle", "trans"):
            streamed_t(mf, am, frozen, stage=STAGE, stage_dir=STAGE_DIR)
            return
        if STAGE == "combine":
            e = stage_energy(STAGE_DIR)
        else:
            e = streamed_t(mf, am, frozen) if STREAM else blocked_t(mf, am, frozen)
        rec["e_t_aug"][f"{f:g}"] = {"k": k, "e_t": e, "streamed": STREAM}
        rec["wall_t_aug_s"][f"{f:g}"] = time.perf_counter() - t0
        if f == 0:
            rec["e_t"] = e
            rec.pop("e_t_error", None)
        receipt.write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: v for k, v in rec.items() if not isinstance(v, (list, dict))}))


STREAM = "--stream" in sys.argv      # streamed_t: r^3 cores on the host (PYTC_HOST_SCRATCH), slabs to the device
# --t-stage {build,cycle,trans,combine} --t-stage-dir D: streamed_t split across jobs (see streamed_t.streamed_t);
# only "combine" writes e_t into the receipt.
STAGE = sys.argv[sys.argv.index("--t-stage") + 1] if "--t-stage" in sys.argv else None
STAGE_DIR = sys.argv[sys.argv.index("--t-stage-dir") + 1] if "--t-stage-dir" in sys.argv else None

if __name__ == "__main__":
    fr = [0.0]
    if "--aug" in sys.argv:
        fr = [float(x) for x in sys.argv[sys.argv.index("--aug") + 1].split(",")]
    main(sys.argv[1], fr)
