"""Route PySCF's lib.einsum through pytblis (PySCF 2.11 only probes the old pyscf.tblis_einsum).

Import before running PySCF code; no-op unless PYSCF_TBLIS=1.
"""
import os

if os.environ.get("PYSCF_TBLIS") == "1":
    import pytblis
    from pyscf.lib import numpy_helper

    class _Shim:
        @staticmethod
        def contract(subscripts, a, b, alpha=1.0, beta=0.0, out=None, **_):
            return pytblis.contract(subscripts, a, b, alpha=alpha, beta=beta, out=out)

    pytblis.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    numpy_helper.tblis_einsum = _Shim
    numpy_helper.FOUND_TBLIS = True
