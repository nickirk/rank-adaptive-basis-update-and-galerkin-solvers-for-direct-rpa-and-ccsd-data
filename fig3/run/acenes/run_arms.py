"""Two matched arms on a Song/Gong/Ye system.

Arm A -- standard drCCD: the plain MP2-preconditioned quadratic fixed point in
the full ov pair space, with no branch control. This is the scheme the paper
reports failing. It is dense (T is nov x nov), so it is the arm that limits the
system size, not ours.

Arm B -- ours: BUG-RPA adaptive low-rank with the branch guard. The paper's
criterion is lam_max(T^dag T) < 1; in our factorized T = U diag(S) U^T that is
max_i S_i^2, available at O(r) every iteration.

Neither arm is allowed to declare success by not being run: arm A records its
lam_max even when it lands unphysical, and a run in which arm A stays physical
is reported as "pathology absent" rather than as a win for arm B.
"""
import argparse, json, time
import numpy as np


from arm_a import run as arm_a_standard_drccd


def arm_b_ours(B_ov, eia, tau, backend):
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                    "../../projects/pytc-ccsd-audit"))
    from pytc.solver.low_scaling_rpa import low_rank_rpa
    t0 = time.time()
    try:
        U, S, it, Ec, diag = low_rank_rpa(B_ov, eia, tau=tau, backend=backend)
        lam = float(np.max(np.asarray(S) ** 2))
        return dict(arm="B-ours", status="converged", iters=int(it),
                    lam_max=lam, physical=bool(lam < 1.0), Ec=float(Ec),
                    rank=int(np.asarray(S).shape[0]), wall=time.time() - t0,
                    max_s_hist=[float(x) for x in getattr(diag, "max_s_hist", [])])
    except RuntimeError as e:            # the guard fired -- report it, never hide it
        return dict(arm="B-ours", status=f"guard-fired: {e}", physical=False,
                    wall=time.time() - t0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("fixture"); p.add_argument("--out", required=True)
    p.add_argument("--tau", type=float, default=1e-4)
    p.add_argument("--backend", default="numpy")
    p.add_argument("--arms", default="AB")
    p.add_argument("--diis", type=int, default=8)
    p.add_argument("--backend-a", default="numpy")
    p.add_argument("--maxiter", type=int, default=50)   # the paper's 50-cycle limit
    a = p.parse_args()

    z = np.load(a.fixture, allow_pickle=True)
    meta = json.loads(str(z["meta"]))
    B_ov, eia = z["B_ov"], z["eia"]
    print("SYSTEM " + json.dumps(meta))

    res = dict(meta=meta, tau=a.tau, maxiter=a.maxiter)
    if "A" in a.arms:
        res["A"] = arm_a_standard_drccd(B_ov, eia, maxiter=a.maxiter,
                                        diis_depth=a.diis, backend=a.backend_a)
        print("ARM_A " + json.dumps({k: v for k, v in res["A"].items() if k != "hist"}))
    if "B" in a.arms:
        res["B"] = arm_b_ours(B_ov, eia, a.tau, a.backend)
        print("ARM_B " + json.dumps({k: v for k, v in res["B"].items()
                                     if k != "max_s_hist"}))
    json.dump(res, open(a.out, "w"), indent=1)
