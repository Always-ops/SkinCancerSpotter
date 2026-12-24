# SkinCancerSpotter

**An open-source research prototype for early skin cancer detection.** Snap a skin spot, answer six questions, and find out how soon to see a GP. Everything runs in the phone's browser, so photos never leave the device.

> [!WARNING]
> SkinCancerSpotter is a student research prototype. It is not a medical device, has not been clinically validated, and must not be used to decide whether to seek care. If a spot worries you, see a doctor.

| 1. Start | 2. Photograph the spot | 3. Answer six questions | 4. See how soon to go |
|:---:|:---:|:---:|:---:|
| <img src="docs/screenshots/1-start.jpg" width="200" alt="Start screen with the slogan Slip. Slop. Slap. Snap."> | <img src="docs/screenshots/2-photo.jpg" width="200" alt="Photo screen with a sample skin spot, marked as sharp enough"> | <img src="docs/screenshots/3-questions.jpg" width="200" alt="Body map with the forearm selected, and yes, no or not sure questions"> | <img src="docs/screenshots/4-advice.jpg" width="200" alt="Result screen: AI skin cancer score 30%, raised risk, see a GP in the next 2 days"> |

<sub>The spot shown is a sample photo from the PAD-UFES-20 dataset (CC BY 4.0), not a user's photo.</sub>

## Why

Skin cancer is easier to treat when it is found early, but dermatologists are scarce in rural and remote areas. SkinCancerSpotter explores whether a phone can help people judge how soon a spot needs a doctor, without naming a diagnosis or giving an all-clear.

## How it works

1. **Photo model:** a ResNet18 looks at the spot.
2. **Questionnaire model:** a random forest reads age, body site and six symptoms.
3. **Combined model:** an SVM weighs both and gives a cancer score.
4. **Advice rules:** the score, warning signs and any disagreement between the models set the advice: see a GP in 2 days, see a GP within a week, or photograph it again in 4 weeks.

Palms, soles, nails and unclear photos get no AI score. Warning signs alone decide the advice.

## Try it

```bash
cd app && python3 -m http.server 8000
```

Open <http://localhost:8000>. Five sample photos are included. The appointment screens are a mock-up: the doctors and clinic are invented, and nothing is booked.

## Results

Tested on PAD-UFES-20 patients that each model did not train on:

| | Shipped model, 286 spots | Same recipe, five other patient groups, 1,338 spots |
|---|---|---|
| Cancers told "2 days" | 133 of 135 | 559 of 576 |
| Cancers told to wait 4 weeks | 0 | 1 |
| Harmless moles and keratoses told "2 days" | 21 of 62 | 31% |

The shipped model separates cancer from non-cancer with an AUC of 0.958. Both columns are optimistic: the 286 spots were scored many times during development, and the cut-off lines were chosen on the other 1,338.

## Known limits

- **New photo sources:** a photo model trained on PAD-UFES-20 alone fell from AUC 0.877 to 0.666 on MILK10k.
- **Melanoma:** only 34 were tested across all six patient groups. 28 were told "2 days" and 6 "within a week".
- **Darker skin:** only 22 of the tested cancers were on Fitzpatrick types 4 to 6, too few to show equal performance.
- **False alarms:** if 2% of checked spots were cancer, only about 5 in 100 people told "2 days" would have it.
- **Pre-cancers:** 32 of the 38 test spots told to wait 4 weeks were actinic keratoses. The app asks those people to show the spot to their GP at the next visit.
- **Other conditions:** the models know six conditions and have no "none of these" answer.

## Repository

| Path | Contents |
|---|---|
| `app/` | The web app, trained weights and sample photos |
| `app/check.js` | Self-check: compares the browser engine with Python and tests the safety rules |
| `models/` | Training notebook, cut-off selection and weight export |
| `models/results/` | Test results and the reference data used by the self-check |

Run the self-check after any change:

```bash
node app/check.js
```

### Retrain

Open `models/SkinCancerSpotter_training.ipynb` in Google Colab with a GPU. It downloads both datasets. To reset the cut-off lines, train the other patient groups with `models/experiments/cv_train.sh`, put the main run in `models/results/cv/fold_0`, then run `choose_lines.py` and `web_export.py`. Each script lists its arguments at the top.

## Background

SkinCancerSpotter grew out of a design by a three-person university student team.

## Help wanted

- Testing on photos from other phones, clinics and skin tones
- Recognising photos and conditions the models have not seen
- Review of the advice rules by GPs and dermatologists

## Licence

The code is MIT. **The trained weights are for non-commercial use only**, and the sample photos are CC BY 4.0. See [DATA_AND_MODEL_LICENSES.md](DATA_AND_MODEL_LICENSES.md) for details and dataset credits.
