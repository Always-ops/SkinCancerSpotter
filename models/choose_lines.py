# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "torchvision", "scikit-learn==1.6.1", "joblib", "pandas", "numpy", "pillow", "scipy"]
# ///
"""Choose the app's cut-off lines from patients that five models never saw (folds 1-5), not from one validation group.

The first version set each line on one validation group of 198 patients. Re-running the same recipe on six different
patient groups moved the urgent line anywhere from 0.095 to 0.391, so one group cannot set it. Here every line comes from
the pooled test patients of fold models 1-5; the shipped model (fold 0) is only checked at the end.

Rules, fixed before looking at the results:
  urgent line   = highest line (0.01 steps) whose one-sided 95% lower confidence bound for cancer sensitivity is >= 95%
  re-check line = highest line where at most 1 cancer in all pooled patients would be told to re-check at home,
                  counting the symptom rule (bled/grew/changed) and the "models disagree" flag
No separate melanoma line: the urgent line is now lower than the old one (0.18), and with only 29 pooled melanomas
no line can be shown to catch 95% of them.

usage: uv run choose_lines.py <PAD dir with metadata.csv + images/> [results/cv]
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import beta
from skincancerspotter_eval import CLASSES, MAL_IDX, Model, flagged, lesion_first, load_pad, patient_folds, run_photos, warning_signs

pad_dir = Path(sys.argv[1]); cv = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).parent / 'results' / 'cv'
pad = load_pad(pad_dir); fold = patient_folds(pad); first = lesion_first(pad)
lower = lambda a, n: 0.0 if a == 0 else float(beta.ppf(0.05, a, n - a + 1))   # one-sided 95% lower bound

rows = []
for k in range(6):
    m = Model(cv / f'fold_{k}', pad[~np.isin(fold, [k, (k + 1) % 7])]); d = pad[(fold == k) & first].reset_index(drop=True)
    E, Pc = run_photos(m.cnn, list(d['path'])); P, R = m.score(E, d)
    y = np.array([CLASSES.index(c) for c in d['diagnostic']])
    rows.append(pd.DataFrame({'fold': k, 'img_id': d['img_id'], 'label': d['diagnostic'], 'y': y, 'score': P[:, MAL_IDX].sum(1),
                              'safety': warning_signs(d) | flagged(Pc, R, P), 'cancer': np.isin(y, MAL_IDX)}))
    print(f'fold {k}: {len(d)} lesions scored')
Z = pd.concat(rows, ignore_index=True); S, F = Z[Z.fold > 0], Z[Z.fold == 0]
c = S[S.cancer]; n = len(c); grid = np.round(np.arange(.01, .5, .01), 2)
t_urgent = float(max(t for t in grid if lower((c.score >= t).sum(), n) >= .95))
low_ok = [t for t in grid if t < t_urgent and (S.cancer & (S.score < t) & ~S.safety).sum() <= 1]
t_low = float(max(low_ok))

def report(G):
    u = G.score >= t_urgent; h = ~u & (G.score < t_low) & ~G.safety; k = int((u & G.cancer).sum()); N = int(G.cancer.sum()); mel = G.y == 4; ben = G.y.isin([3, 5]); ack = G.y == 2
    return {'lesions': len(G), 'cancers': N, 'cancers_urgent': k, 'sensitivity': round(k / N, 4), 'sensitivity_low95': round(lower(k, N), 4),
            'cancers_told_home': int((h & G.cancer).sum()), 'melanomas': int(mel.sum()), 'melanomas_urgent': int((u & mel).sum()), 'melanomas_told_home': int((h & mel).sum()),
            'nev_sek_urgent': round(float(u[ben].mean()), 4), 'ack_urgent': round(float(u[ack].mean()), 4), 'told_home': round(float(h.mean()), 4),
            'told_home_that_are_ack': int((h & ack).sum()), 'told_home_n': int(h.sum())}
out = {'t_urgent': t_urgent, 't_low': t_low, 't_mel': None, 'chosen_on': 'pooled test patients of fold models 1-5', 'rule': 'see choose_lines.py',
       'folds_1_5': report(S), 'check_shipped_model_fold_0': report(F)}
(cv / 'lines.json').write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
