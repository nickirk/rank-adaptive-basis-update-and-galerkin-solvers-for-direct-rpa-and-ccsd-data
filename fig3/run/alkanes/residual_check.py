"""Verify the low-rank ||R||_F identity against a dense brute force."""
import numpy as np


def residual_blocks(Vm, U, S, d_pair):
    """R = B + A T + T A + T B T  with  A = diag(d) + 2 Vm Vm^T,
    B = 2 Vm Vm^T,  T = U diag(S) U^T.   Returns X, Y block lists with
    R = sum_k X_k Y_k^T, all factors N x (small)."""
    Du = d_pair[:, None] * U
    G = Vm.T @ U                      # naux x r
    US = U * S[None, :]
    GS = G * S[None, :]               # naux x r
    Y1 = 2.0 * Vm + 2.0 * (US @ G.T)
    Y2 = US
    Y3 = Du * S[None, :] + 2.0 * (Vm @ GS) + 2.0 * (US @ (G.T @ GS))
    return [Vm, Du, U], [Y1, Y2, Y3]


def residual_fro(Vm, U, S, d_pair):
    X, Y = residual_blocks(Vm, U, S, d_pair)
    total = 0.0
    for k in range(3):
        for l in range(3):
            total += float(np.sum((X[k].T @ X[l]) * (Y[k].T @ Y[l])))
    return float(np.sqrt(max(total, 0.0)))


def _dense(Vm, U, S, d_pair):
    B = 2.0 * (Vm @ Vm.T)
    A = np.diag(d_pair) + B
    T = (U * S[None, :]) @ U.T
    return B + A @ T + T @ A + T @ B @ T


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    for N, naux, r in ((60, 11, 5), (120, 23, 9), (200, 40, 17)):
        Vm = rng.standard_normal((N, naux)) * 0.1
        U, _ = np.linalg.qr(rng.standard_normal((N, r)))
        S = rng.standard_normal(r)
        d = rng.uniform(0.5, 3.0, N)
        Rd = _dense(Vm, U, S, d)
        ref = float(np.linalg.norm(Rd, "fro"))
        got = residual_fro(Vm, U, S, d)
        # also confirm R is symmetric in this convention
        asym = float(np.linalg.norm(Rd - Rd.T, "fro")) / ref
        print(f"N={N:4d} naux={naux:3d} r={r:3d}  dense={ref:.10e}  lowrank={got:.10e}"
              f"  relerr={abs(got-ref)/ref:.2e}  asym={asym:.1e}")
