# CO/Cu(111) BUG-RPA workflow

Truncation study of BUG-RPA (`pytc.solver.low_scaling_rpa.low_rank_rpa`) on the CO/Cu(111) adsorption
energy: does a low-rank threshold `tau` that is good enough for the interaction correlation energy at one
slab size stay good at the next?  Task #175, `#proj-low-scaling-ccsd`.

| file | does |
|---|---|
| `geometry.py N` | (NxN) four-layer Cu(111) + one atop CO (1/N² ML) from Ye's relaxed (2x2) atop cell (`data/`) |
| `cocu.py scf SYSTEM GEOM` | Fermi-smeared PBE at Γ, GDF, Ye's MCAO-cc-pVDZ / GTH-q19; saves `SYSTEM_smeared.npz` |
| `scan.py NPZ OUT --rule R --tau ...` | BUG-RPA rows (one solve per tau), optional frequency-integration reference |
| `fcdmft_ref.py NPZ OUT` | exact RPA of the same saved state with fcdmft's periodic Γ kernel |
| `plot.py manifest.json STEM` | interaction error vs tau and vs rank, timing, table; input hashes in the summary |
| `slurm/*.sbatch` | the three job types, with measured Grace sizes in their headers |

`SYSTEM` is `co`, `cu` or `co_cu`.  All three are in one cell with ghosts (counterpoise), so they share
one set of 3-index integrals, and `co_cu` starts from the sum of the two fragment densities.

## Pipeline

```
python geometry.py 4                                  # atop4x4_surf+mol.{xyz,alat}
python cocu.py scf co atop4x4_surf+mol                # builds cderi_atop4x4_surf+mol.h5
python cocu.py scf cu atop4x4_surf+mol
python cocu.py scf co_cu atop4x4_surf+mol --fragments
python scan.py cu_smeared.npz scan_cu.json --rule relative --tau 0.05 0.01 0.003
python fcdmft_ref.py cu_smeared.npz fcdmft_cu.json
python plot.py manifest.json fig
```

## Decisions that are not obvious from the code

- **SCF.** The four-layer q19 slab sloshes from the minao guess: energies swing by 10³–10⁴ Ha for the
  first ~10 cycles under any DIIS.  Plain DIIS then diverges; damping the extrapolated Fock
  (`diis_damp=0.7`, 6 vectors) converges 2x2, 3x3 and 4x4 (4x4 slab: 49 cycles).  Tried and dropped:
  ADIIS/EDIIS stages (stall at |g|~0.2, plain DIIS from there diverges again), Kerker mixing, sigma
  annealing, discarding the diffuse Cu s shell or near-dependent directions (does not stop the
  divergence), and an integer-occupation stage (ill-posed at Γ: 0.04 eV gap).
- **Smeared reference.** sigma = 0.005 Ha Fermi.  The saved window is f > 1e-8 / f < 2 - 1e-8;
  `load_pairs` cuts it to pytc's (and fcdmft's) 1e-6 window.  `weighted_pairs` also drops pairs whose
  occupation difference is <= 1e-6, which fcdmft keeps: 3x3 metals differ from fcdmft by ~2e-6 Ha,
  0.017 meV in the interaction energy (CO, which has no such pairs: 1.5e-10 Ha).
- **Acceptance.** `scan.py`/`fcdmft_ref.py` require the SCF receipt `converged=True`.  The 3x3 metal
  states failed only PySCF's final extra-cycle check after a converged DIIS loop; the owner accepted those
  exact files, which `--accept` encodes by SHA-256.  Any change to the NPZ voids it.
- **Frequency reference.** Metals have structure at w ~ min gap: use w0 ~ 0.05 Ha.  Four grids
  (100/200 points at 0.05, 200 at 0.5, 400 at 0.005) agree to 1e-3 meV in the 3x3 interaction energy.
- **Walltime.** Cost per tau roughly doubles below 0.003 and each tau is a separate solve, so put each
  expensive threshold in its own job.  Two 3x3 scans lost tau = 1e-4 to the 23 h limit.

## Results (3x3, 36 Cu; interaction correlation error vs the 400-point reference)

| tau | relative | rank slab / CO/Cu | absolute | rank slab / CO/Cu |
|---|---|---|---|---|
| 0.01 | 10.9 meV | 1924 / 1967 | 242.5 meV | 1634 / 1636 |
| 0.003 | 1.25 meV | 3699 / 3756 | −9.30 meV | 3035 / 3092 |
| 0.001 | 1.01 meV | 4883 / 4956 | 1.73 meV | 4337 / 4394 |
| 0.0003 | −0.20 meV | 6483 / 6590 | −0.22 meV | 5890 / 5980 |

- Relative beats absolute at matched rank up to ~4400; they meet at 3e-4.
- The interaction error does not transfer from 2x2 (39.0 / 7.8 / 0.40 meV at 0.01 / 0.003 / 0.001); the
  per-Cu total error does (127 vs 117, 9.1 vs 8.2, 1.6 vs 1.35 meV/Cu).  The change from tau to the next
  tighter tau on the target system tracked the true error at 0.01 (9.7 vs 10.9 meV) but not at 0.003,
  where the CO/Cu-minus-slab and CO error terms improve by the same ~1 meV and cancel.
