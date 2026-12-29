# Skin Disease Detection Using Deep Learning and Explainable Classification

A multimodal system that classifies a skin lesion into six conditions from a photo, structured
clinical data and clinical text, shows where the image model looked (Grad-CAM), and gives
rule-based guidance.

**Not a medical device.** Student research project. It must not be used to diagnose or to rule out disease.

![Workflow](docs/workflow.png)

## Results

Held-out DermatoNet test set: 339 cases that were not used for training or for choosing models.

| Input | Accuracy | Macro F1 | Macro AUROC |
|---|---|---|---|
| Image (EfficientNet-B0) | 53.7% | 0.50 | 0.80 |
| Clinical data (Random Forest) | 53.1% | 0.49 | 0.83 |
| Clinical text (TF-IDF + logistic regression) | 61.4% | 0.60 | 0.89 |
| **All three, fused** | **67.0%** | **0.65** | **0.91** |

95% confidence interval for the full system: accuracy 62% to 72%, macro F1 0.58 to 0.70.

![Performance by input](docs/figures/modalities.png)
![Confusion matrix](docs/figures/confusion_matrix.png)

**Cancer alert.** The app also adds up the probabilities of the three cancers. The cut-off was set on
development data to catch 95% of cancers. On the test set it caught 127 of 136
(sensitivity 93%) with specificity 59%, so about 4 in 10 harmless lesions are also flagged.

### Second dataset: PAD-UFES-20

PAD-UFES-20 has 2,298 phone photos of 1,373 patients with the same six conditions, from a different service.
It was used twice.

1. **Cross-dataset test.** The model trained on DermatoNet only was tested on all 2,298 photos, none of which it had seen.
2. **More training photos.** The image model was then retrained with 1,839 of them. The other 459 photos (273 patients)
   were held out, with no patient in both groups.

| Photo only, accuracy | Trained on DermatoNet only | Trained on both |
|---|---|---|
| PAD-UFES-20, all photos | 55.3% | not a fair test, most were trained on |
| PAD-UFES-20, held-out patients | 53.2% | **73.0%** |
| DermatoNet test | 49.3% | **53.7%** |

![Effect of adding the second dataset](docs/figures/more_data.png)

- The gain on PAD-UFES-20 is clear (95% interval +15 to +25 points). On the DermatoNet test the full system went from 65.2%
  to 67.6%, which is within the margin of error for 339 cases (95% interval -1 to +6 points). That was measured before the
  change for partly filled forms described below; the full system now scores 67.0%.
- Only the photos were used for training. PAD-UFES-20 has no clinical notes, and its missing answers follow the diagnosis,
  so a clinical model would learn from what was not recorded.

### Partly filled clinical forms

Testing on PAD-UFES-20 exposed a fault: every unanswered question was read as "no", so giving a few details made the
result much worse than giving none. It was fixed in three ways, all chosen on development data.

- An unanswered question is now "not known", which is different from "no". In the app, a box under each group rules out
  the findings that are not selected.
- The Random Forest is also trained on copies of each record with a random share of the answers hidden.
- In the weighted average, the clinical weight is multiplied by the square root of the share of the form that is filled in.

| Accuracy with six answers (age, gender, itch, pain, bleeding, growth) | Photo only | Photo + 6 answers, before | Photo + 6 answers, now |
|---|---|---|---|
| DermatoNet test | 53.7% | 38.1% | **55.2%** |
| PAD-UFES-20, held-out patients | 73.0% | 37.7% | **73.6%** |

![Accuracy by how much of the form is filled in](docs/figures/short_form.png)

A short form no longer hurts, but it adds little. The clear gain comes from a full form or from clinical notes.

## How each workflow step is implemented

| Workflow step | Implementation |
|---|---|
| Load dataset, validation and cleaning, handle error | `src/data_validation.py`. Checks files, labels and duplicates; every removal is logged in `outputs/validation_log.csv` |
| Image preprocessing, feature extraction | `src/image_model.py`. Resize to 224 x 224, normalise, augment; EfficientNet-B0 with ImageNet weights, last two stages fine-tuned |
| Clinical preprocessing and model | `src/clinical_model.py`. Impute, one-hot encode, normalise age; Random Forest that accepts missing answers |
| Text preprocessing and model | `src/text_model.py`. Clean, lemmatise, TF-IDF (1-2 grams); logistic regression |
| Multimodal fusion, prediction | `src/fusion.py`. Late fusion of three 6-value vectors: concatenation and weighted average are compared on development data, and the better one is kept (weighted average, weights image 0.15, clinical 0.25, text 0.6 when the form is full) |
| Grad-CAM | `src/gradcam.py` |
| Second dataset, cross-dataset test | `src/pad_ufes.py`, `src/external_test.py` |
| Recommendation | `src/recommendation.py`, `src/recommendations.json` |
| Display results | `app.py` (Streamlit) |

**Evaluation.** 20% of cases are held out for testing. On the other 80%, 5-fold cross-validation
produces out-of-fold feature vectors, so the fusion model never learns from predictions a branch made
on its own training data.

**Recommendation rules.** The predicted category sets a starting urgency. Safety rules can only raise it:
melanoma probability of 20% or more, combined cancer probability above the alert cut-off, reported bleeding,
ulceration or growth, a weakened immune system or previous skin cancer, and low model confidence. The app
shows which rule fired, and when a warning is raised for a benign category it replaces the usual "no treatment
needed" text. The guidance text is general information and has not been reviewed by a clinician.

## Data decisions

DermatoNet2026 has 1,719 records; 1,694 are used.

- **25 photos removed.** 23 are copies of photos filed under two or more different diagnoses, so their label
  cannot be trusted. 2 are repeats within one class. Recropped and recoloured copies are included, which a
  file-hash check does not find.
- **Columns written after the diagnosis are not model inputs.** `malignant`, `benign`, `infectious` and `other`
  restate the label. The treatment flags and `suggested_conduct` record what the specialist decided once the
  diagnosis was known: 677 of the 678 cancers are marked as referred, for example. None of these exist when a new
  patient is seen. They are used to report what specialists did for each condition, not to predict it.
  With them included the test macro F1 would read 0.80 instead of 0.65, but that gain is not real.
- **Negations are kept in the text.** Standard stop-word removal turns `initial_hypothesis_not_cancer` into
  "initial hypothesis cancer".
- **Age 0** is treated as missing (17 records).

![Effect of label leakage](docs/figures/leakage.png)

## Run it

You need **Python 3.12** and an internet connection for the first start. The trained models are included, so there is nothing to train.
No GitHub account or Git is needed.

1. **[Download the project (ZIP)](https://github.com/varsh171105/SkinDiseasePrediction/archive/refs/heads/main.zip)** and extract it.
2. Open the extracted folder that contains `app.py`, then follow the steps for your computer.

### Windows

1. Install [Python 3.12](https://www.python.org/downloads/release/python-31210/) (choose **Windows installer (64-bit)** near the bottom of that page). On the first screen, tick **Add python.exe to PATH**.
2. Move the project to a short path such as `C:\skin`. Very long folder names can stop TensorFlow from installing.
3. In File Explorer, open the folder that contains `app.py`, click the address bar, type `cmd` and press Enter.
4. Run these one at a time. The second one can take several minutes.

```bat
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run app.py
```

### Mac or Linux

Open a terminal in the folder that contains `app.py`:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

The app opens at <http://localhost:8501>. To start it again later, only the last command is needed. Press Ctrl + C to stop it.

### Tests and retraining

```bash
.venv/bin/python -m pytest -q      # Windows: .venv\Scripts\python -m pytest -q
```

To retrain, add the data as described in [data/README.md](data/README.md), then:

```bash
.venv/bin/python run_pipeline.py                # about 50 minutes on an Apple M1, no GPU
.venv/bin/python run_pipeline.py --no-pad       # DermatoNet only, about 20 minutes
.venv/bin/python run_pipeline.py --skip-image   # everything except EfficientNet-B0
```

## Limitations

- The photo branch is weak on its own, and hair can distract it. The system relies mostly on clinical data and text.
- Six conditions only. Anything else is forced into one of them.
- Only the photo branch has been tested fully on a second dataset. PAD-UFES-20 has six of the clinical answers and no
  clinical text.
- DermatoNet does not record skin tone. Where PAD-UFES-20 does, only 11 photos show the darkest types (Fitzpatrick V and VI),
  so performance on dark skin is unknown.
- Melanoma and squamous cell carcinoma are small classes, so their scores are uncertain. The full system named the
  right category for 16 of 23 melanomas and 12 of 24 squamous cell carcinomas in the DermatoNet test set.
- The lesion descriptions used in training were written by specialists. Notes typed by a non-specialist are
  likely to give weaker results.

## Data credit

PAD-UFES-20: Pacheco et al., "PAD-UFES-20: A skin lesion dataset composed of patient data and clinical images collected
from smartphones", *Data in Brief* 32 (2020), 106221. [Mendeley Data](https://data.mendeley.com/datasets/zr7vgbcyr2), CC BY 4.0.
