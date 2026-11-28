# Rank-adaptive basis-update and Galerkin solvers for direct RPA and CCSD — data

Data, plotting scripts and calculation scripts for the main-text figures. Each folder is self-contained, except
that Fig. 7 collects timings whose data and run scripts stay in the folders of Figs. 3, 5 and 6:

- `figN/data/` — the files the plot reads
- `figN/plot/` — the plotting script; `python figN/plot/plot_figN.py` writes `figN/figN.pdf`
- `figN/run/` — the drivers and job scripts that produced the data

Plotting needs Python 3, NumPy and Matplotlib (tested with Python 3.13.5, NumPy 2.3.2, Matplotlib 3.10.8).
The calculation scripts are kept as run. They call the BUG solvers in `pytc` at the commits listed below, PySCF
(2.11.0 for the canonical references), and `fcdmft` for frequency-integration dRPA references. Their Slurm cards
contain the cluster paths and environments of the original runs; adjust these before rerunning.

## Fig. 1 — BUG schematic
Drawing only, no data.

## Fig. 2 — comparison with exact spectral truncation, (H2O)5, cc-pVDZ
Panel (a) shows the exact dRPA and CCSD amplitude spectra with the BUG core values at τ = 1e-4; panel (b) shows
dRPA and CCSD energy errors, BUG as crosses and the rank-matched spectral reference as open circles. The same plot script also writes `fig2/figS1.pdf`, Supplementary Fig. S1,
which adds direct and full MP2 from the same data.

| data | run |
|---|---|
| `bug_schematic_water5.json` (spectrum) | `bug_schematic_data.py` (pytc 45f1bf9) |
| `bug_vs_eigenbasis.json` (direct MP2, dRPA) | `bug_vs_eigenbasis.py` |
| `full_mp2_ccsd.json` (full MP2, CCSD) | `full_mp2_ccsd.py` (pytc 19af7f2) |
| `ccsd_vs_eigenbasis.json` (CCSD spectrum, BUG-CCSD core values, subspace diagnostics) | `ccsd_vs_eigenbasis.py` + `ccsd_vs_eigenbasis.sbatch` (pytc 19af7f2, one H200) |

Geometry: `run/manifest_water_martinez.json`. The first three ran on a workstation. `ccsd_vs_eigenbasis.py` repeats the
CCSD series of `full_mp2_ccsd.py` and keeps the core and basis; it reproduces those ranks and BUG energies to 2e-14 Eh.

## Fig. 3 — molecular dRPA
Panels (a), (b) acenes; (c) largest eigenvalue against the gap; (d) retained rank; (e) relative energy error. The
solver wall times of the same runs are in Fig. 7(d).

| panel / data | run |
|---|---|
| (a)–(c) acenes and Li clusters: `branch-acenes.json`, `lambda-vs-gap.json` | `run/acenes/`: `build_fixture.py`, `arm_a.py` (projected BUG), `run_arms.py`, `freq_ref.py` (frequency-integration reference), `scf_strategies.py`; cards `submit_*.sbatch` (pytc 076a063). Geometries from Ye's supporting data (cited in the SI). |
| (d), (e) alkanes C5–C60: `alkane-ladder.json` | `run/alkanes/rpa_v2_driver.py` + `submit_cseries.sbatch` (pytc a7420aa); geometries from `make_alkane_manifest.py` → `dev_rpa_manifest_alkane_v2.json` |
| (d), (e) and Fig. 7(d): alkanes C70–C130, host-backed | `run/alkanes/rpa_jax_arms_driver.py` + `submit_scaling_ladder.sbatch` (C70–C100), `submit_solver_ext*.sbatch` (C110–C130) (pytc 076a063) |
| alkane reference: `alkane-fcdmft-reference.json` | `run/alkanes/alkane_fcdmft_ref.py` + `alkane_ref.sbatch` |
| (d), (e) water 5–50: `water-clusters.json` | `run/water/`: `parse_martinez_waters.py`, `water_stage.py`, `rpa_jax_arms_driver.py` via `submit_water_ladder.sbatch`; references `fcdmft_water_rpa.py` + `submit_fcdmft_ref.sbatch` |
| (d), (e) water 75/100/130 (SPC) | `run/water/`: `make_water_clusters.py` + `spc216.gro` → `water_*.xyz`; `bug_rpa_water.py`, `gpu_inputs.py`; cards `scratch75.sbatch`, `scratch100_cpu.sbatch`, `w130_gpu_inputs.sbatch`, `w130_bouchet_solve.sbatch`; references `water_fcdmft_ref.py` + `.sbatch` |
| Fig. 7(d): H200 host-backed timings (`h200_host_backed_timing`) | `run/water/w_h200_timing.sbatch` (50, 75, 100 waters) and `run/water/w130_h200_timing.sbatch` (130 waters: 6 CPU threads, host buffers on node-local NVMe) with `gpu_inputs.py`, `bug_rpa_water.py` (pytc 19af7f2) |

The alkane C70–C130 receipts record a driver hash that differs from the archived `rpa_jax_arms_driver.py`; the card
hash matches.

## Fig. 4 — CO on Cu(111), MCAO-cc-pVDZ / GTH-PBE
`run/`: `geometry.py` (builds the N×N cell from `run/data/atop_surf+mol.xyz`), `cocu.py`, `scan.py`, `fcdmft_ref.py`,
cards in `run/slurm/`, basis and pseudopotential in `run/data/`. These are a consolidated version of the original one-off
drivers. They reproduce the original (3×3) CO energy exactly.

## Fig. 5 — BUG-CCSD for water clusters, TZVP
| data | run |
|---|---|
| `ccsd-water-clusters.json`, BUG 5–15 | `run/bug/profile_bugccsd_5acdbdc_tzvp.py` + `submit_t169_tzA.sbatch` (pytc 5acdbdc) |
| BUG 20–35 | `run/bug/profile_bugccsd_e85c833.py` + `submit_t169_fold.sbatch`, `submit_t169_f30.sbatch`, `submit_t169_f35.sbatch` (pytc e85c833) |
| canonical DF-CCSD references | `run/reference/pyscf_ccsd_ref.py` + `submit_pyscf_ref_tzvp.sbatch` (10–20); `pyscf_ccsd_ref_tblis.py` + `tblis_patch.py` (25, 30) |
| `cpu-timing-matched-stop.json` (plotted in Fig. 7(a), (b)) | `run/cpu-timing/`: BUG `bug_ccsd_cpu.sbatch` + `profile_bugccsd_main.py` (pytc d5a8bab, NumPy/BLAS path; solver source archived in `pytc_d5a8bab/`, see its README); canonical `ref_tblis_N.sbatch` + `tstamp.py`; tables `collect_cpu_timing.py`, `matched_stop_tables.py`; 35-water row `add_bug_only_rows.py`; process-peak memory and the 330 GB canonical runs `add_process_peaks.py` |

Basis `run/jgauss-tzp1.nw`; geometries `run/manifest_water_martinez.json`. RR-CCSD values are digitized from
Hohenstein and Martínez (cited in the paper). Panel (a) is the retained rank and panel (b) the relative energy error.

## Fig. 6 — benzene dimers (S22 PD and T-shaped)
| data | run |
|---|---|
| `benzene-dimer.json` (CCSD and (T) IE errors) | `run/`: `systems.py`, `s22_benzene_dimers.json`, `bug_ccsd_t.py`, `t_from_amps.py`, `blocked_t.py`, `streamed_t.py`; cards in `run/bug/` (pytc adf0f56) |
| `benzene-dimer-unprojected-t.json` (conventional and projected (T)) | `run/bug/unproj_t.py` + `unproj_t.sbatch`; `proj_t_matched.sbatch`, `proj_t_list.sbatch` (run `t_from_amps.py`) |
| canonical DF-CCSD(T) references | `run/reference/pyscf_ccsd_t_ref.py` + `pyscf_ref.sbatch` |
| `timing-matched-stop.json` (CPU time, plotted in Fig. 7(c)) | `run/cpu-timing/`: BUG `bug_loose_ie.sbatch`; canonical `canon_ccsd_tblis.sbatch` (aDZ, aTZ), `canon_ccsd_stage.sbatch` + `canon_ccsd_mono.sbatch` (aQZ); `tstamp.py`, `collect_cpu_timing.py`, `matched_stop_tables.py` (pytc d5a8bab) |
| `timing-projected-t-cpu.json` (CPU wall time of projected against canonical (T), PD dimer; Supplementary Table S5) | `run/cpu-timing/`: projected `t_cpu.sbatch` (runs `t_from_amps.py`, pytc adf0f56); canonical `canon_t_cpu.sbatch` (aTZ), `canon_t_stage.sbatch` (aQZ, from the amplitudes saved by `canon_ccsd_stage.sbatch`) |

Geometries `data/pd.xyz`, `data/tshaped.xyz` are the S22 structures in `run/s22_benzene_dimers.json`.

## Fig. 7 — solver cost
`python fig7/plot/plot_fig7.py` writes `fig7/fig7.pdf` and prints the log-log fits of the CPU CCSD times quoted in the
Supplementary Material.

| panel | data | run |
|---|---|---|
| (a) water clusters, canonical over BUG CPU time: total solve and one iteration at the final rank | `fig5/data/cpu-timing-matched-stop.json`, `fig7/data/water_cpu_per_iteration.json` | `fig5/run/cpu-timing/` (see Fig. 5); `fig7/run/make_per_iteration_json.py` reads the iteration lines of the BUG solver logs in `fig7/run/logs/` |
| (b) peak memory of the same runs | `fig5/data/cpu-timing-matched-stop.json` (`*_process_peak_gib`, `canonical_low_limit_runs`, `bug_only_rows`) | `fig5/run/cpu-timing/add_process_peaks.py` |
| (c) PD benzene dimer, canonical over BUG CPU time by basis | `fig6/data/timing-matched-stop.json` | `fig6/run/cpu-timing/` (see Fig. 6) |
| (d) BUG-dRPA wall time on one H200 | `fig3/data/alkane-ladder.json` (`host_backed`), `fig3/data/water-clusters.json` (`h200_host_backed_timing`) | `fig3/run/alkanes/`, `fig3/run/water/` (see Fig. 3) |

In (a), the time of one iteration at the final rank is the mean over the iterations run entirely at the final rank.
In (b), each value is the peak resident set of the process in decimal GB (the records hold GiB). The canonical values
at 25 and 30 waters are from runs with a 330 GB memory limit; the canonical 35-water run exceeded its job limit (a
scheduler request of 480G, which is 480 GiB or 515 GB).
