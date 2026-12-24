# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "torchvision", "scikit-learn==1.6.1", "joblib", "pandas", "numpy", "pillow"]
# ///
"""Export the trained SkinCancerSpotter models for the phone app (app/model/).

Reads cnn_resnet18.pt and rf_svm.joblib from the Colab run, checks that they reproduce the Colab test result for the
photo model, takes the cut-off lines from choose_lines.py (pooled patients of five other models, not one validation
group), and writes plain weight files that app/engine.js runs in the browser.

usage: uv run web_export.py <dir with cnn_resnet18.pt + rf_svm.joblib> <PAD dir with metadata.csv + images/> <app dir>
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.metrics import balanced_accuracy_score
from skincancerspotter_eval import CLASSES, MAL_IDX, MEAN, STD, SYM, Model, flagged, lesion_first, load_pad, patient_folds, preprocess, run_photos, warning_signs

src, pad_dir, app = (Path(a) for a in sys.argv[1:4])
out = app / 'model'; out.mkdir(parents=True, exist_ok=True)
lines = json.loads((Path(__file__).parent / 'results/cv/lines.json').read_text())
t_urgent, t_low, t_mel = lines['t_urgent'], lines['t_low'], lines['t_mel']

pad = load_pad(pad_dir); fold = patient_folds(pad); LES = lesion_first(pad)
te = pad[(fold == 0) & LES].reset_index(drop=True)          # the shipped model was trained with folds 2-6
m = Model(src, pad[fold > 1]); cnn, rf, svm, s_img, s_tab, cols = m.cnn, m.rf, m.svm, m.s_img, m.s_tab, m.cols
regions = sorted(c.split('=', 1)[1] for c in cols if c.startswith('region='))
y_te = np.array([CLASSES.index(l) for l in te['diagnostic']])
E_te, Pc_te = run_photos(cnn, list(te['path'])); Ps_te, Pr_te = m.score(E_te, te)
cnn = cnn.cpu()                                               # weights are written from the CPU copy

ba = balanced_accuracy_score(y_te, Pc_te.argmax(1))
want = pd.read_csv(src / 'results_test.csv').set_index('branch').loc['CNN (image)', 'balanced_acc']
assert abs(ba - want) < .003, f'photo model gives balanced accuracy {ba:.3f}, the Colab run gave {want:.3f}: wrong weights or patient split?'

# Full app rule on the test lesions (same logic as app/index.html triage()).
score = Ps_te[:, MAL_IDX].sum(1); is_mal = np.isin(y_te, MAL_IDX); safe = warning_signs(te) | flagged(Pc_te, Pr_te, Ps_te)
urgent = score >= t_urgent if t_mel is None else (score >= t_urgent) | (Ps_te[:, CLASSES.index('MEL')] >= t_mel)
level = np.where(urgent, 'urgent', np.where((score >= t_low) | safe, 'review', 'monitor'))
print(f'photo model reproduced (balanced accuracy {ba:.3f}); lines {t_urgent}/{t_low} from {lines["chosen_on"]}')
print(f'test cancers urgent {(level[is_mal] == "urgent").sum()}/{is_mal.sum()}, told to re-check at home {(level[is_mal] == "monitor").sum()}/{is_mal.sum()}')
tab_ = pd.crosstab(pd.Series(np.array(CLASSES)[y_te], name='true'), pd.Series(level, name='app advice'))
print(tab_); tab_.to_csv(src / 'app_triage_test.csv')

# ---------- pack named arrays into binary files + a manifest ----------
def pack(name, arrays, dtype, max_bytes=10_000_000):
    man, parts, buf, off = {}, [], bytearray(), 0
    for k, a in arrays.items():
        b = np.ascontiguousarray(a, dtype=dtype).tobytes()
        man[k] = {'offset': off, 'shape': list(np.shape(a))}; buf += b; off += len(b)
    for i in range(0, len(buf), max_bytes):
        p = f'{name}.{i // max_bytes}.bin'; (out / p).write_bytes(bytes(buf[i:i + max_bytes])); parts.append(p)
    return {'dtype': np.dtype(dtype).name, 'parts': parts, 'bytes': len(buf), 'arrays': man}

# CNN: fold every BatchNorm into the conv before it, store as float16.
def fold(conv, bn):
    s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    return (conv.weight * s[:, None, None, None]).detach().numpy(), (bn.bias - bn.running_mean * s).detach().numpy()

cw, layers = {}, []
def add(tag, conv, bn, stride, pad_, relu):
    w, b = fold(conv, bn); cw[tag + '.w'], cw[tag + '.b'] = w, b
    layers.append({'name': tag, 'k': conv.kernel_size[0], 'stride': stride, 'pad': pad_, 'cin': w.shape[1], 'cout': w.shape[0], 'relu': relu})
add('conv1', cnn.conv1, cnn.bn1, 2, 3, True)
for li in range(1, 5):
    for bi, blk in enumerate(getattr(cnn, f'layer{li}')):
        t = f'l{li}.{bi}'; st = blk.conv1.stride[0]
        add(t + '.a', blk.conv1, blk.bn1, st, 1, True)
        add(t + '.b', blk.conv2, blk.bn2, 1, 1, False)
        if blk.downsample is not None:
            add(t + '.d', blk.downsample[0], blk.downsample[1], st, 0, False)
cw['fc.w'], cw['fc.b'] = cnn.fc.weight.detach().numpy(), cnn.fc.bias.detach().numpy()
cnn_man = pack('cnn', cw, np.float16)
cnn_man['layers'] = layers

# Random Forest: flat node arrays; a leaf is stored as left = -(leaf id + 1).
feat, thr, left, right, leaves, roots = [], [], [], [], [], []
for est in rf.estimators_:
    tr = est.tree_; base = len(feat); roots.append(base)
    for n in range(tr.node_count):
        if tr.children_left[n] == -1:
            v = tr.value[n][0]; full_v = np.zeros(6); full_v[rf.classes_] = v / v.sum()
            feat.append(-1); thr.append(0); left.append(-(len(leaves) + 1)); right.append(0); leaves.append(full_v)
        else:
            feat.append(tr.feature[n]); thr.append(tr.threshold[n])
            left.append(base + tr.children_left[n]); right.append(base + tr.children_right[n])
rf_i = pack('rf_i', {'feature': np.array(feat), 'left': np.array(left), 'right': np.array(right), 'roots': np.array(roots)}, np.int32)
rf_f = pack('rf_f', {'threshold': np.array(thr), 'leaves': np.array(leaves)}, np.float32)

# SVM (libsvm one-vs-one with Platt pairwise probabilities) and the two scalers.
sv_f = pack('svm', {'sv': svm.support_vectors_, 'dual_coef': svm._dual_coef_, 'intercept': svm._intercept_,
                    'probA': svm.probA_, 'probB': svm.probB_, 'img_mean': s_img.mean_, 'img_scale': s_img.scale_,
                    'tab_mean': s_tab.mean_, 'tab_scale': s_tab.scale_}, np.float32)

meta = {'classes': CLASSES, 'malignant': ['BCC', 'SCC', 'MEL'], 'tab_columns': cols, 'regions': regions,
        'svm_gamma': float(svm._gamma), 'svm_classes': svm.classes_.tolist(), 'svm_n_support': svm.n_support_.tolist(),
        't_urgent': t_urgent, 't_low': t_low, 't_mel': t_mel, 'sym_yes': m.p_yes, 'mean': MEAN.tolist(), 'std': STD.tolist(),
        'files': {'cnn': cnn_man, 'rf_i': rf_i, 'rf_f': rf_f, 'svm': sv_f}}
(out / 'meta.json').write_text(json.dumps(meta))

# Reference outputs for app/check.js: the first 6 test photos, with their recorded answers and with every answer "Not sure".
six, unsure = te[:6], te[:6].assign(**{q: 'UNK' for q in SYM}); ans = {'True': 'yes', 'False': 'no'}
Pu, Ru = m.score(E_te[:6], unsure)
ref = {'photos': [preprocess(p).ravel().tolist() for p in six['path']],
       'answers': [{'age': float(r.age), 'region': r.region, 'symptoms': {q: ans.get(str(r[q]), 'unknown') for q in SYM}} for _, r in six.iterrows()],
       'cnn': Pc_te[:6].tolist(), 'recorded': {'rf': Pr_te[:6].tolist(), 'svm': Ps_te[:6].tolist()}, 'all_unsure': {'rf': Ru.tolist(), 'svm': Pu.tolist()}}
(src / 'js_reference.json').write_text(json.dumps(ref))
print('wrote', sorted(p.name for p in out.iterdir()))
