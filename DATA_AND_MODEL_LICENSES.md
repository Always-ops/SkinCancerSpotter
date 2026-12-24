# Data and model licences

The MIT licence in `LICENSE` covers the source code only. These files have their own terms:

| Files | Terms | Why |
|---|---|---|
| `app/model/` (trained weights) | CC BY-NC 4.0, non-commercial use only | The photo model was trained partly on MILK10k, which is CC BY-NC 4.0 |
| `app/samples/`, `app/samples.json`, the sample photos shown in `docs/screenshots/`, `models/pad_patient_folds.json`, and the photos and answers in `models/results/run3_PAD_MILK/js_reference.json` | CC BY 4.0 | Taken from PAD-UFES-20. Photos were cropped to the centre square and resized |

## Sources

- **PAD-UFES-20:** Pacheco et al. (2020), *Data in Brief*, [doi:10.1016/j.dib.2020.106221](https://doi.org/10.1016/j.dib.2020.106221). Dataset: [doi:10.17632/zr7vgbcyr2.1](https://doi.org/10.17632/zr7vgbcyr2.1), CC BY 4.0.
- **MILK10k:** MILK study team, ISIC Archive, [doi:10.34970/648456](https://doi.org/10.34970/648456), CC BY-NC 4.0. No MILK10k photos are included here.
