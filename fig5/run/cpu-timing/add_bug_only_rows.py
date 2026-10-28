"""Fig. 5(b) (Ke 185c86e8, option c): add BUG-only water points beyond the canonical series to the matched-stop data.

The canonical 35-water CPU run (Grace 61818275) ran out of memory in its first CCSD iteration, so canonical timings stop
at 30 waters. For each BUG-only cluster this records the measured BUG solver time and, explicitly labelled as NOT
measured, the canonical matched-stop time extrapolated from the existing N_15_30 log-log fit in the same file
(band: exponent +- std_err, pivoted at the fit value at N = 30).
Usage: python add_bug_only_rows.py ALRC_DATA_DIR receipts/bug_water_35_61731796.json [...]"""
import json
import sys
from pathlib import Path

data_path = Path(sys.argv[1]) / 'ccsd-water-clusters/data/cpu-timing-matched-stop.json'
d = json.loads(data_path.read_text())
fit = d['loglog_fits']['N_15_30']['canonical_matched_s']
p, a, se = fit['exponent'], fit['prefactor_s'], fit['std_err']
rows = {r['n_water']: r for r in d.get('bug_only_rows', [])}
for f in sys.argv[2:]:
    b = json.loads(Path(f).read_text())
    n = int(b['tag'].rsplit('_', 1)[1])
    job = Path(f).stem.rsplit('_', 1)[1]
    c = a * n ** p
    c30 = a * 30 ** p
    lo, hi = c30 * (n / 30) ** (p - se), c30 * (n / 30) ** (p + se)
    rows[n] = dict(n_water=n, bug_s=b['wall_solver_s'], bug_e_corr=b['e_corr'], bug_job=f'Grace {job}',
                   bug_code=b['source'], bug_tol=b['tol'], bug_peak_rss_gib=b['peak_rss_gib'],
                   canonical_measured=False,
                   canonical_matched_s_extrapolated=c, canonical_matched_s_extrapolated_band=[lo, hi],
                   canonical_extrapolation='N_15_30 log-log fit of canonical_matched_s (exponent %.3f +- %.3f); '
                                           'canonical 35-water run Grace 61818275 OOM in its first CCSD iteration' % (p, se),
                   ratio_bug_over_canonical_extrapolated=b['wall_solver_s'] / c)
d['bug_only_rows'] = [rows[k] for k in sorted(rows)]
d['bug_only_note'] = ('BUG-only clusters beyond the measured canonical series; canonical values there are fit '
                      'extrapolations, never measurements (Ke 185c86e8, option c).')
data_path.write_text(json.dumps(d, indent=1) + '\n')
for r in d['bug_only_rows']:
    print(r['n_water'], round(r['bug_s']), 'canon extrap', round(r['canonical_matched_s_extrapolated']),
          [round(x) for x in r['canonical_matched_s_extrapolated_band']], 'ratio', round(r['ratio_bug_over_canonical_extrapolated'], 3))
