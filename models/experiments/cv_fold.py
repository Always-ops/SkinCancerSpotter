import os
SMOKE = os.environ.get('SKINCANCERSPOTTER_SMOKE', '0') == '1'   # tiny run to test the pipeline
USE_MILK = True
CROSS_FIT = False        # True: out-of-fold CNN embeddings for SVM training (about 3x slower, cleaner)
BALANCE_BLOCKS = True    # stop 512 image features from swamping the questionnaire features in the SVM
SEED, IMG, BATCH = 42, 224, 64
EPOCHS = 2 if SMOKE else 12
NUM_WORKERS = 0   # local run on macOS: no worker processes
DATA = os.environ.get('SKINCANCERSPOTTER_DATA', '/content/data')
OUT = os.environ.get('SKINCANCERSPOTTER_OUT', '/content/skincancerspotter_out')
CLASSES = ['BCC', 'SCC', 'ACK', 'SEK', 'MEL', 'NEV']   # PAD-UFES-20 diagnostic classes
MALIGNANT = ['BCC', 'SCC', 'MEL']

import json, random, shutil, time, urllib.request, zipfile
from pathlib import Path
import numpy as np, pandas as pd
random.seed(SEED); np.random.seed(SEED)
try:
    from google.colab import drive
    drive.mount('/content/drive')
    OUT = '/content/drive/MyDrive/SkinCancerSpotter_out'
except Exception:
    pass
Path(DATA).mkdir(parents=True, exist_ok=True); Path(OUT).mkdir(parents=True, exist_ok=True)

PAD_URL = 'https://data.mendeley.com/public-files/datasets/zr7vgbcyr2/files/{}/file_downloaded'
PAD_FILES = {'metadata.csv': 'fa850265-57da-48f0-ba3e-998b3e44b1f6',
             'imgs_part_1.zip': '1cc2f71f-20a2-412d-b746-a9b9bc20c966',
             'imgs_part_2.zip': '559a60ed-5504-475d-996c-6a8bc253b5e7',
             'imgs_part_3.zip': '34dcdf8e-e5f1-4b35-aa0b-5135051ff852'}
MILK_URL = 'https://isic-archive.s3.amazonaws.com/dois/10.34970-648456/'
MILK_FILES = {'milk10k.zip': 'milk10k.zip', 'training_gt.csv': 'supplements/training_gt.csv',
              'training_input.csv': 'supplements/training_input.csv', 'training_supp.csv': 'supplements/training_supp.csv'}

def fetch(url, dest):
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    print('downloading', dest.name, '...', flush=True)
    tmp = dest.with_name(dest.name + '.part')
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})   # Mendeley rejects Python's default agent
    with urllib.request.urlopen(req) as r, open(tmp, 'wb') as f:
        shutil.copyfileobj(r, f, 1 << 20)
    tmp.rename(dest)
    return dest

def unzip_flat(zpath, dest_dir):
    dest_dir = Path(dest_dir); dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zpath) as z:
        for n in z.namelist():
            if n.lower().endswith(('.png', '.jpg', '.jpeg')):
                target = dest_dir / Path(n).name
                if not target.exists():
                    with z.open(n) as src, open(target, 'wb') as dst:
                        shutil.copyfileobj(src, dst)

pad_dir, milk_dir = Path(DATA) / 'pad', Path(DATA) / 'milk'
pad_dir.mkdir(exist_ok=True); milk_dir.mkdir(exist_ok=True)
if not SMOKE:
    for name, fid in PAD_FILES.items():
        f = fetch(PAD_URL.format(fid), pad_dir / name)
        if name.endswith('.zip'):
            unzip_flat(f, pad_dir / 'images')
    if USE_MILK:
        for name, rel in MILK_FILES.items():
            f = fetch(MILK_URL + rel, milk_dir / name)
            if name.endswith('.zip'):
                unzip_flat(f, milk_dir / 'images')
print('PAD images :', len(list((pad_dir / 'images').glob('*.png'))))
print('MILK images:', len(list((milk_dir / 'images').glob('*.jpg'))))

from sklearn.model_selection import StratifiedGroupKFold
pad = pd.read_csv(pad_dir / 'metadata.csv')
pad['label'] = pad['diagnostic']
pad['path'] = [str(pad_dir / 'images' / f) for f in pad['img_id']]
pad = pad[pad['path'].map(os.path.exists)].reset_index(drop=True)

fold = np.zeros(len(pad), dtype=int)
sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)
for k, (_, idx) in enumerate(sgkf.split(pad, pad['label'], pad['patient_id'])):
    fold[idx] = k
K = int(os.environ.get('SKINCANCERSPOTTER_FOLD', '0')); pad['split'] = np.select([fold == K, fold == (K + 1) % 7], ['test', 'val'], 'train')   # 7-fold rotation
assert not set(pad[pad.split == 'test'].patient_id) & set(pad[pad.split != 'test'].patient_id)
print(pd.crosstab(pad['label'], pad['split']))

def map_milk(cls, full):
    full = str(full)
    if cls == 'BCC': return 'BCC'
    if cls == 'MEL': return 'MEL'
    if cls == 'NV': return 'NEV'
    if cls == 'SCCKA': return 'SCC'
    if cls == 'AKIEC': return 'SCC' if ('Bowen' in full or 'in situ' in full) else 'ACK'
    if cls == 'BKL': return 'SEK' if full.startswith('Seborrheic') else None
    return None

milk = pd.DataFrame(columns=['path', 'label'])
if USE_MILK:
    gt = pd.read_csv(milk_dir / 'training_gt.csv')
    gt['cls'] = gt.drop(columns='lesion_id').idxmax(axis=1)
    inp = pd.read_csv(milk_dir / 'training_input.csv')
    inp = inp[inp['image_type'].str.startswith('clinical')]          # close-ups only, no dermoscopy
    supp = pd.read_csv(milk_dir / 'training_supp.csv')[['isic_id', 'diagnosis_full']]
    milk = inp.merge(gt[['lesion_id', 'cls']], on='lesion_id').merge(supp, on='isic_id', how='left')
    milk['label'] = [map_milk(c, f) for c, f in zip(milk['cls'], milk['diagnosis_full'])]
    milk = milk.dropna(subset=['label'])
    milk['path'] = [str(milk_dir / 'images' / f'{i}.jpg') for i in milk['isic_id']]
    milk = milk[milk['path'].map(os.path.exists)].reset_index(drop=True)
    print('\nMILK10k close-ups used:'); print(milk['label'].value_counts())

import torch, torch.nn as nn, torchvision
from torchvision import transforms as T
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
DEVICE = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
torch.manual_seed(SEED)
print('device:', DEVICE)

def load_square(path, size=256):
    im = Image.open(path).convert('RGB'); w, h = im.size; s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    return np.asarray(im.resize((size, size), Image.BILINEAR))

paths = list(pad['path']) + list(milk['path'])
with ThreadPoolExecutor(8) as ex:
    CACHE = dict(zip(paths, ex.map(load_square, paths)))
print('cached', len(CACHE), 'images')

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
train_tf = T.Compose([T.RandomResizedCrop(IMG, scale=(0.7, 1.0)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                      T.RandomRotation(20), T.ColorJitter(0.2, 0.2, 0.2, 0.02), T.ToTensor(), T.Normalize(MEAN, STD)])
eval_tf = T.Compose([T.Resize(IMG), T.ToTensor(), T.Normalize(MEAN, STD)])

class Lesions(torch.utils.data.Dataset):
    def __init__(self, paths, labels, tf):
        self.p, self.y, self.tf = list(paths), [CLASSES.index(l) for l in labels], tf
    def __len__(self):
        return len(self.p)
    def __getitem__(self, i):
        return self.tf(Image.fromarray(CACHE[self.p[i]])), self.y[i]

from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score, recall_score, confusion_matrix

def make_cnn():
    m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    m.fc = nn.Linear(512, len(CLASSES))
    return m.to(DEVICE)

@torch.no_grad()
def predict(model, paths, embed=False):
    model.eval()
    paths = list(paths)
    dl = torch.utils.data.DataLoader(Lesions(paths, ['BCC'] * len(paths), eval_tf), batch_size=BATCH, num_workers=NUM_WORKERS)
    body = nn.Sequential(*list(model.children())[:-1])
    probs, feats = [], []
    for x, _ in dl:
        f = body(x.to(DEVICE)).flatten(1)
        probs.append(torch.softmax(model.fc(f), 1).cpu()); feats.append(f.cpu())
    P, F = torch.cat(probs).numpy(), torch.cat(feats).numpy()
    return (P, F) if embed else P

def train_cnn(train_df, val_df, epochs=EPOCHS, tag='cnn'):
    model = make_cnn()
    counts = train_df['label'].value_counts().reindex(CLASSES).fillna(0).values
    w = torch.tensor(len(train_df) / (len(CLASSES) * np.maximum(counts, 1)), dtype=torch.float32, device=DEVICE)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    body_params = [p for n, p in model.named_parameters() if not n.startswith('fc.')]
    opt = torch.optim.AdamW([{'params': body_params, 'lr': 1e-4}, {'params': model.fc.parameters(), 'lr': 1e-3}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    dl = torch.utils.data.DataLoader(Lesions(train_df['path'], train_df['label'], train_tf), batch_size=BATCH,
                                     shuffle=True, num_workers=NUM_WORKERS)
    yv = [CLASSES.index(l) for l in val_df['label']]
    best, best_state = -1.0, None
    for ep in range(epochs):
        model.train(); t0, tot = time.time(), 0.0
        for x, y in dl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad(); loss = loss_fn(model(x), y); loss.backward(); opt.step()
            tot += loss.item() * len(y)
        sched.step()
        bacc = balanced_accuracy_score(yv, predict(model, val_df['path']).argmax(1))
        print(f'[{tag}] epoch {ep + 1}/{epochs}  loss {tot / len(train_df):.3f}  val balanced acc {bacc:.3f}  ({time.time() - t0:.0f}s)')
        if bacc > best:
            best, best_state = bacc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model

pad_tr, pad_va, pad_te = (pad[pad.split == s].reset_index(drop=True) for s in ['train', 'val', 'test'])
img_train = pd.concat([pad_tr[['path', 'label']], milk[['path', 'label']]], ignore_index=True)
print('image-branch training photos:', len(img_train), '| PAD validation:', len(pad_va), '| PAD test:', len(pad_te))
cnn = train_cnn(img_train, pad_va)
P_cnn_va, E_va = predict(cnn, pad_va['path'], embed=True)
P_cnn_te, E_te = predict(cnn, pad_te['path'], embed=True)
P_cnn_tr, E_tr = predict(cnn, pad_tr['path'], embed=True)   # in-sample embeddings unless CROSS_FIT

if CROSS_FIT:   # out-of-fold embeddings so the SVM is trained on features the CNN has not memorised
    inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    for k, (a, b) in enumerate(inner.split(pad_tr, pad_tr['label'], pad_tr['patient_id'])):
        tr_k = pd.concat([pad_tr.iloc[a][['path', 'label']], milk[['path', 'label']]], ignore_index=True)
        m_k = train_cnn(tr_k, pad_va, tag=f'cnn-fold{k + 1}')
        P_cnn_tr[b], E_tr[b] = predict(m_k, pad_tr.iloc[b]['path'], embed=True)

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, GridSearchCV
SYM = ['itch', 'grew', 'hurt', 'changed', 'bleed', 'elevation']                            # always recorded
HIST = ['gender', 'smoke', 'drink', 'pesticide', 'skin_cancer_history', 'cancer_history']  # missing together in 35% of rows
NUM_HIST = ['fitspatrick', 'diameter_1', 'diameter_2']
EXCLUDED = ['biopsed', 'patient_id', 'lesion_id', 'img_id', 'background_father', 'background_mother',
            'has_piped_water', 'has_sewage_system']   # label leakage, identifiers, Brazil-specific
REGIONS = sorted(pad['region'].dropna().unique())

def tab_features(df, extended=False):
    X = pd.DataFrame({'age': df['age'].astype(float)}, index=df.index)
    for r in REGIONS:
        X[f'region={r}'] = (df['region'] == r).astype(float)
    for c in SYM:
        v = df[c].astype(str)
        X[f'{c}=yes'] = (v == 'True').astype(float)
        X[f'{c}=unknown'] = (v == 'UNK').astype(float)
    if extended:
        for c in HIST:
            v = df[c].astype(str)
            for val in sorted(set(pad[c].dropna().astype(str))):
                X[f'{c}={val}'] = (v == val).astype(float)
        for c in NUM_HIST:
            X[c] = df[c].fillna(-1).astype(float)
    return X

def full_proba(model, X):
    P = np.zeros((len(X), len(CLASSES)))
    P[:, model.classes_] = model.predict_proba(X)
    return P

y_tr, y_va, y_te = (np.array([CLASSES.index(l) for l in d['label']]) for d in (pad_tr, pad_va, pad_te))

def fit_rf(Xtr):
    grid = GridSearchCV(RandomForestClassifier(n_estimators=200 if SMOKE else 500, class_weight='balanced_subsample',
                                               max_features='sqrt', random_state=SEED, n_jobs=-1),
                        {'max_depth': [None, 12], 'min_samples_leaf': [1, 3]}, scoring='balanced_accuracy',
                        cv=GroupKFold(n_splits=3 if SMOKE else 5), n_jobs=-1)
    grid.fit(Xtr, y_tr, groups=pad_tr['patient_id'])
    print('RF best params:', grid.best_params_, '| CV balanced acc', round(grid.best_score_, 3))
    return grid.best_estimator_

Xs_tr, Xs_va, Xs_te = (tab_features(d) for d in (pad_tr, pad_va, pad_te))
rf = fit_rf(Xs_tr)
P_rf_va, P_rf_te = full_proba(rf, Xs_va), full_proba(rf, Xs_te)

imp = pd.Series(rf.feature_importances_, index=Xs_tr.columns)
print('\nMost important questionnaire fields:')
print(imp.groupby(lambda c: c.split('=')[0]).sum().sort_values(ascending=False).head(8).round(3))

# Leakage check: the extended model looks better, for the wrong reason.
Xe_tr, Xe_te = tab_features(pad_tr, True), tab_features(pad_te, True)
rf_ext = fit_rf(Xe_tr)
blank = pad_te['smoke'].isna().values
print(f'\nTest photos with the history block missing: {blank.sum()}, of which malignant: '
      f'{pad_te.loc[blank, "label"].isin(MALIGNANT).sum()}')
print('Balanced accuracy, extended (leaky) RF:', round(balanced_accuracy_score(y_te, full_proba(rf_ext, Xe_te).argmax(1)), 3),
      '| safe RF:', round(balanced_accuracy_score(y_te, P_rf_te.argmax(1)), 3))

from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
s_img, s_tab = StandardScaler().fit(E_tr), StandardScaler().fit(Xs_tr)

def fuse(E, X):
    A, B = s_img.transform(E), s_tab.transform(X)
    if BALANCE_BLOCKS:
        A, B = A / np.sqrt(A.shape[1]), B / np.sqrt(B.shape[1])
    return np.hstack([A, B])

F_tr, F_va, F_te = fuse(E_tr, Xs_tr), fuse(E_va, Xs_va), fuse(E_te, Xs_te)
g0 = 1.0 / (F_tr.shape[1] * F_tr.var())
svm_grid = GridSearchCV(SVC(kernel='rbf', class_weight='balanced', probability=True, random_state=SEED),
                        {'C': [1] if SMOKE else [0.1, 1, 10], 'gamma': [g0] if SMOKE else [g0 * 0.1, g0, g0 * 10]},
                        scoring='balanced_accuracy', cv=GroupKFold(n_splits=3 if SMOKE else 5), n_jobs=-1)
svm_grid.fit(F_tr, y_tr, groups=pad_tr['patient_id'])
svm = svm_grid.best_estimator_
print('SVM best params:', svm_grid.best_params_, '| CV balanced acc', round(svm_grid.best_score_, 3))
P_svm_va, P_svm_te = full_proba(svm, F_va), full_proba(svm, F_te)

import matplotlib.pyplot as plt
MAL_IDX = [CLASSES.index(c) for c in MALIGNANT]
LES = (~pad_te.duplicated(['patient_id', 'lesion_id'])).values   # one index photo per lesion
yL = y_te[LES]

def malignant_prob(P):
    return P[:, MAL_IDX].sum(1)

def summary(name, P, y):
    pred, mal = P.argmax(1), np.isin(y, MAL_IDX)
    row = {'branch': name, 'balanced_acc': balanced_accuracy_score(y, pred), 'macro_F1': f1_score(y, pred, average='macro'),
           'malignant_AUC': roc_auc_score(mal, malignant_prob(P)) if mal.any() and (~mal).any() else np.nan}
    rec = recall_score(y, pred, labels=list(range(len(CLASSES))), average=None, zero_division=0)
    row.update({f'recall_{c}': r for c, r in zip(CLASSES, rec)})
    return row

res = pd.DataFrame([summary('CNN (image)', P_cnn_te[LES], yL),
                    summary('Random Forest (questionnaire)', P_rf_te[LES], yL),
                    summary('SVM (fused)', P_svm_te[LES], yL)]).set_index('branch').round(3)
print(f'Test lesions: {LES.sum()}  (MEL: {(yL == CLASSES.index("MEL")).sum()})')
print(res.T)
res.to_csv(Path(OUT) / 'results_test.csv')

def pick_threshold(P, y, target=0.95):
    m, mal = malignant_prob(P), np.isin(y, MAL_IDX)
    if not mal.any():
        return 0.5
    for t in np.sort(np.unique(m))[::-1]:
        if (m[mal] >= t).mean() >= target:
            return float(t)
    return float(m.min())

t_urgent = pick_threshold(P_svm_va, y_va)
urgent = malignant_prob(P_svm_te[LES]) >= t_urgent
mal, benign = np.isin(yL, MAL_IDX), np.isin(yL, [CLASSES.index('NEV'), CLASSES.index('SEK')])
disagree = P_cnn_te[LES].argmax(1) != P_rf_te[LES].argmax(1)
top2 = np.sort(P_svm_te[LES], 1)[:, -2:]
flagged = disagree | (top2[:, 1] < 0.5) | (top2[:, 1] - top2[:, 0] < 0.15)
tri = {'urgent_threshold': t_urgent,
       'O1_malignant_sensitivity': float(urgent[mal].mean()) if mal.any() else None,
       'O2_benign_NEV_SEK_urgent': float(urgent[benign].mean()) if benign.any() else None,
       'O3_flag_rate': float(flagged.mean())}
for c in MALIGNANT:
    k = yL == CLASSES.index(c)
    tri[f'urgent_rate_{c}'] = float(urgent[k].mean()) if k.any() else None
print(json.dumps(tri, indent=2))
json.dump(tri, open(Path(OUT) / 'triage_test.json', 'w'), indent=2)

cm = confusion_matrix(yL, P_svm_te[LES].argmax(1), labels=list(range(len(CLASSES))))
fig, ax = plt.subplots(figsize=(5.2, 4.4))
ax.imshow(cm, cmap='Blues')
ax.set_xticks(range(len(CLASSES)), CLASSES); ax.set_yticks(range(len(CLASSES)), CLASSES)
ax.set_xlabel('Predicted'); ax.set_ylabel('True')
for i in range(len(CLASSES)):
    for j in range(len(CLASSES)):
        ax.text(j, i, cm[i, j], ha='center', va='center', fontsize=9, color='white' if cm[i, j] > cm.max() / 2 else 'black')
ax.set_title('Fused SVM — PAD-UFES-20 test lesions')
fig.tight_layout(); fig.savefig(Path(OUT) / 'confusion_svm.png', dpi=200); plt.close('all')

def grad_cam(model, path):
    model.eval(); acts, grads = {}, {}
    h1 = model.layer4.register_forward_hook(lambda m, i, o: acts.__setitem__('a', o))
    h2 = model.layer4.register_full_backward_hook(lambda m, gi, go: grads.__setitem__('g', go[0]))
    x = eval_tf(Image.fromarray(CACHE[path])).unsqueeze(0).to(DEVICE)
    out = model(x); c = out.argmax(1).item()
    model.zero_grad(); out[0, c].backward()
    h1.remove(); h2.remove()
    w = grads['g'].mean((2, 3), keepdim=True)
    cam = torch.relu((w * acts['a']).sum(1)).squeeze().detach().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return c, np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize((256, 256), Image.BILINEAR)) / 255.0

ex = pad_te.loc[pad_te.label == 'MEL', 'path'].iloc[0] if (pad_te.label == 'MEL').any() else pad_te['path'].iloc[0]
c, cam = grad_cam(cnn, ex)
fig, axs = plt.subplots(1, 2, figsize=(7, 3.6))
axs[0].imshow(CACHE[ex]); axs[0].set_title('Photo')
axs[1].imshow(CACHE[ex]); axs[1].imshow(cam, cmap='jet', alpha=0.45); axs[1].set_title(f'Grad-CAM: predicted {CLASSES[c]}')
for a in axs: a.axis('off')
fig.tight_layout(); fig.savefig(Path(OUT) / 'gradcam_example.png', dpi=200); plt.close('all')

import joblib
torch.save(cnn.state_dict(), Path(OUT) / 'cnn_resnet18.pt')
joblib.dump({'rf': rf, 'svm': svm, 'scaler_img': s_img, 'scaler_tab': s_tab, 'tab_columns': list(Xs_tr.columns),
             'classes': CLASSES, 'urgent_threshold': t_urgent}, Path(OUT) / 'rf_svm.joblib')
print('saved to', OUT)