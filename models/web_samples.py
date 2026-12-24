# /// script
# requires-python = ">=3.11"
# dependencies = ["scikit-learn==1.6.1", "pandas", "numpy", "pillow"]
# ///
"""Copy a few PAD-UFES-20 photos into app/samples/ with their recorded answers (samples.json).

usage: uv run web_samples.py <PAD dir> <app dir> IMG_ID:Label [IMG_ID:Label ...]
Only photos from test or validation patients are accepted, so the models never trained on them.
Validation photos helped choose the triage thresholds; samples.json records which split each photo is from.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

pad_dir, app = Path(sys.argv[1]), Path(sys.argv[2])
pad = pd.read_csv(pad_dir / 'metadata.csv')
fold = np.zeros(len(pad), dtype=int)
for k, (_, idx) in enumerate(StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=42).split(pad, pad['diagnostic'], pad['patient_id'])):
    fold[idx] = k
held_out = pad[fold <= 1].assign(split=np.where(fold[fold <= 1] == 0, 'test', 'validation')).set_index('img_id')
(app / 'samples').mkdir(parents=True, exist_ok=True)
out = []
for arg in sys.argv[3:]:
    img_id, label = arg.split(':', 1)
    r = held_out.loc[img_id]   # KeyError means the photo is from a training patient
    im = Image.open(pad_dir / 'images' / img_id).convert('RGB'); w, h = im.size; s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((512, 512), Image.LANCZOS)
    name = img_id.replace('.png', '.jpg'); im.save(app / 'samples' / name, quality=90)
    ans = {k: {'True': 'yes', 'False': 'no'}.get(str(r[k]), 'unknown') for k in ['itch', 'grew', 'hurt', 'changed', 'bleed', 'elevation']}
    out.append({'src': f'samples/{name}', 'label': label, 'img_id': img_id, 'diagnosis': r['diagnostic'],
                'split': r['split'], 'region': r['region'], 'age': int(r['age']), 'ans': ans})
(app / 'samples.json').write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
