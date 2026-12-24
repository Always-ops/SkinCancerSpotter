# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow"]
# ///
"""Pack PAD-UFES-20 for Colab when Mendeley is down: centre-square crop, 512x512, JPEG quality 95, plus metadata.csv.

usage: uv run make_pad_pack.py <dir with metadata.csv + images/*.png> <output zip>
Every backbone in the comparison crops the same centre square and downsizes to 224 or 448 px anyway.
"""
import io, sys, zipfile
from pathlib import Path
from PIL import Image
src, out = Path(sys.argv[1]), Path(sys.argv[2])
pngs = sorted((src / 'images').glob('*.png'))
with zipfile.ZipFile(out, 'w', zipfile.ZIP_STORED) as z:
    z.write(src / 'metadata.csv', 'metadata.csv')
    for i, p in enumerate(pngs):
        im = Image.open(p).convert('RGB'); w, h = im.size; s = min(w, h)
        im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((512, 512), Image.LANCZOS)
        buf = io.BytesIO(); im.save(buf, 'JPEG', quality=95)
        z.writestr(f'images/{p.stem}.jpg', buf.getvalue())
        if i % 500 == 0: print(i, '/', len(pngs), flush=True)
print('wrote', out, len(pngs), 'images', f'{out.stat().st_size / 1e6:.0f} MB')
