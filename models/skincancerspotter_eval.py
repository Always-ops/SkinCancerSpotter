"""The app's scoring in Python, shared by choose_lines.py and web_export.py so both use exactly the same steps."""
import itertools, json
from pathlib import Path
import joblib, numpy as np, pandas as pd, torch, torch.nn as nn, torchvision
from PIL import Image

CLASSES = ['BCC', 'SCC', 'ACK', 'SEK', 'MEL', 'NEV']
MAL_IDX = [0, 1, 4]
SYM = ['itch', 'grew', 'hurt', 'changed', 'bleed', 'elevation']
MEAN, STD = np.array([0.485, 0.456, 0.406], 'f4'), np.array([0.229, 0.224, 0.225], 'f4')
DEV = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'


def load_pad(pad_dir):
    pad = pd.read_csv(Path(pad_dir) / 'metadata.csv')
    pad['path'] = [str(Path(pad_dir) / 'images' / f) for f in pad['img_id']]
    return pad


def patient_folds(pad):
    """The seven patient folds used by every training run (fixed file: newer scikit-learn versions split differently)."""
    return pad['patient_id'].map(json.loads((Path(__file__).parent / 'pad_patient_folds.json').read_text())).to_numpy(int)


def lesion_first(pad):
    return (~pad.duplicated(['patient_id', 'lesion_id'])).to_numpy()


def preprocess(path):
    """Centre square -> 256 -> 224, normalised: the notebook's evaluation transform."""
    im = Image.open(path).convert('RGB'); w, h = im.size; s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((256, 256), Image.BILINEAR)
    return ((np.asarray(im.resize((224, 224), Image.BILINEAR), 'f4') / 255 - MEAN) / STD).transpose(2, 0, 1)


def load_cnn(path):
    m = torchvision.models.resnet18(); m.fc = nn.Linear(512, 6)
    m.load_state_dict(torch.load(path, map_location='cpu')); return m.eval()


@torch.no_grad()
def run_photos(cnn, paths):
    """Photo features (512 numbers) and photo-model class chances."""
    cnn = cnn.to(DEV); body = nn.Sequential(*list(cnn.children())[:-1]); E, P = [], []
    for i in range(0, len(paths), 64):
        f = body(torch.from_numpy(np.stack([preprocess(p) for p in paths[i:i + 64]])).to(DEV)).flatten(1)
        E.append(f.cpu().numpy()); P.append(torch.softmax(cnn.fc(f), 1).cpu().numpy())
    return np.concatenate(E), np.concatenate(P)


class Model:
    """One trained run: photo model, questionnaire forest and combined SVM. `train` is the PAD rows it was trained on."""

    def __init__(self, folder, train):
        folder = Path(folder); b = joblib.load(folder / 'rf_svm.joblib')
        self.cnn = load_cnn(folder / 'cnn_resnet18.pt')
        self.rf, self.svm, self.s_img, self.s_tab, self.cols = b['rf'], b['svm'], b['scaler_img'], b['scaler_tab'], b['tab_columns']
        v = {q: train[q].astype(str) for q in SYM}
        self.p_yes = {q: float((v[q] == 'True').sum() / v[q].isin(['True', 'False']).sum()) for q in SYM}

    def tab(self, df):
        X = pd.DataFrame({'age': df['age'].astype(float).to_numpy()})
        for c in self.cols:
            if c.startswith('region='): X[c] = (df['region'].to_numpy() == c[7:]).astype(float)
        for q in SYM:
            v = df[q].astype(str).to_numpy(); X[f'{q}=yes'] = (v == 'True') * 1.0; X[f'{q}=unknown'] = (v == 'UNK') * 1.0
        return X[self.cols]

    def score(self, E, df):
        """Combined and questionnaire class chances. A "Not sure" answer is averaged over yes and no, weighted by how
        often people said yes in training: "unknown" is too rare in training for the SVM to read it (see engine.js)."""
        rows, idx, w = [], [], []
        for i, r in enumerate(df[['age', 'region'] + SYM].to_dict('records')):
            unsure = [q for q in SYM if str(r[q]) not in ('True', 'False')]
            for ans in itertools.product((True, False), repeat=len(unsure)):
                rows.append({**r, **dict(zip(unsure, ans))}); idx.append(i)
                w.append(float(np.prod([self.p_yes[q] if a else 1 - self.p_yes[q] for q, a in zip(unsure, ans)])))
        X, idx, w = self.tab(pd.DataFrame(rows)), np.array(idx), np.array(w)[:, None]
        A, B = self.s_img.transform(E[idx]), self.s_tab.transform(X)
        Z = np.hstack([A / np.sqrt(A.shape[1]), B / np.sqrt(B.shape[1])]); P, R = np.zeros((len(df), 6)), np.zeros((len(df), 6))
        for out, model, M in ((P, self.svm, Z), (R, self.rf, X)):
            np.add.at(out, (idx[:, None], model.classes_[None]), w * model.predict_proba(M))
        return P, R


def flagged(photo, answers, both):
    """The app's "models disagree" flag: different top classes, or a combined result that is not clear-cut."""
    s = np.sort(both, 1)
    return (photo.argmax(1) != answers.argmax(1)) | (s[:, -1] < .5) | (s[:, -1] - s[:, -2] < .15)


def warning_signs(df):
    return df[['bleed', 'grew', 'changed']].astype(str).eq('True').any(axis=1).to_numpy()
