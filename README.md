# Skin Disease Detection Using Deep Learning and Explainable Classification

A multimodal system that classifies a skin lesion into six conditions from a photo, structured
clinical data and clinical text, shows where the image model looked (Grad-CAM), and gives
rule-based guidance.

**Not a medical device.** Student research project. It must not be used to diagnose or to rule out disease.

![Workflow](docs/workflow.png)

## Results

Held-out test set: 339 cases that were not used for training or for choosing models.

| Input | Accuracy | Macro F1 | Macro AUROC |
|---|---|---|---|
| Image (EfficientNet-B0) | 49.3% | 0.43 | 0.79 |
| Clinical data (Random Forest) | 53.7% | 0.50 | 0.83 |
| Clinical text (TF-IDF + logistic regression) | 61.4% | 0.60 | 0.89 |
| **All three, fused** | **65.2%** | **0.62** | **0.90** |

95% confidence interval for the full system: accuracy 60% to 70%, macro F1 0.56 to 0.68.

![Performance by input](docs/figures/modalities.png)
![Confusion matrix](docs/figures/confusion_matrix.png)

**Cancer alert.** The app also adds up the probabilities of the three cancers. The cut-off was set on
development data to catch 95% of cancers. On the test set it caught 130 of 136
(sensitivity 96%) with specificity 49%, so about half of the harmless lesions are also flagged.

## How each workflow step is implemented

| Workflow step | Implementation |
|---|---|
| Load dataset, validation and cleaning, handle error | `src/data_validation.py`. Checks files, labels and duplicates; every removal is logged in `outputs/validation_log.csv` |
| Image preprocessing, feature extraction | `src/image_model.py`. Resize to 224 x 224, normalise, augment; EfficientNet-B0 with ImageNet weights, last two stages fine-tuned |
| Clinical preprocessing and model | `src/clinical_model.py`. Impute, one-hot encode, normalise age; Random Forest |
| Text preprocessing and model | `src/text_model.py`. Clean, lemmatise, TF-IDF (1-2 grams); logistic regression |
| Multimodal fusion, prediction | `src/fusion.py`. Late fusion of three 6-value vectors: concatenation and weighted average are compared on development data, and the better one is kept (weighted average, weights image 0.15, clinical 0.45, text 0.4) |
| Grad-CAM | `src/gradcam.py` |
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
  With them included the test macro F1 would read 0.79 instead of 0.62, but that gain is not real.
- **Negations are kept in the text.** Standard stop-word removal turns `initial_hypothesis_not_cancer` into
  "initial hypothesis cancer".
- **Age 0** is treated as missing (17 records).

![Effect of label leakage](docs/figures/leakage.png)

## Run it

Python 3.12.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py          # trained models are included
pytest -q
```

To retrain, add the data as described in [data/README.md](data/README.md), then:

```bash
python run_pipeline.py                # about 20 minutes on an Apple M1, no GPU
python run_pipeline.py --skip-image   # everything except EfficientNet-B0
```

## Limitations

- The photo branch is weak on its own, and hair can distract it. The system relies mostly on clinical data and text.
- Six conditions only. Anything else is forced into one of them.
- One dataset from one teledermatology service. It has not been tested on an independent dataset, and skin tone
  is not recorded, so performance across skin tones is unknown.
- Melanoma (116 cases) and squamous cell carcinoma (119 cases) are small classes, so their scores are uncertain.
- The lesion descriptions used in training were written by specialists. Notes typed by a non-specialist are
  likely to give weaker results.
