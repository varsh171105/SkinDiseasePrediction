"""Paths, class names and feature groups shared by every stage."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("DERMATONET_DATA", ROOT / "data"))
IMAGE_DIR = DATA / "images"                      # images/<ICD folder>/<img_id>
METADATA_CSV = DATA / "metadata.csv"
ENGLISH_TEXT_CSV = DATA / "clinical_text_english.csv"
PAD_DIR = DATA / "pad_ufes"                      # second dataset, see src/pad_ufes.py
MODELS = ROOT / "models"
OUTPUTS = ROOT / "outputs"
CACHE = OUTPUTS / "cache"

SEED = 42
IMG_SIZE = 224
N_FOLDS = 5
TEST_FRACTION = 0.20

# Fixed class order used by every model and every feature vector.
ICD_CODES = ["C43", "C44-BCC", "C44-SCC", "D22", "L57.0", "L82"]
CLASS_NAMES = ["Melanoma", "Basal Cell Carcinoma", "Squamous Cell Carcinoma",
               "Nevus", "Actinic Keratosis", "Seborrheic Keratosis"]
MALIGNANT = ["Melanoma", "Basal Cell Carcinoma", "Squamous Cell Carcinoma"]
MODALITIES = ["image", "clinical", "text"]

# --- Structured clinical data -------------------------------------------------
NUMERIC = ["age"]
CATEGORICAL = ["gender", "lesion_evolution"]
HISTORY = ["personal_history", "family_history", "immunosuppression", "biopsy_performed",
           "ongoing_treatment", "comorbidities", "diagnostic_hypothesis_reported"]
SYMPTOMS = ["risk_factor", "pain", "new_lesion", "worsening", "itch", "sensitivity",
            "asymmetry", "blister", "crust", "erythema", "erosion", "scale", "exudate",
            "hypochromia", "infiltration", "patch", "nodule", "papule", "pearly",
            "pigmentation", "plaque", "purpuric", "pus", "pustule", "bleeding", "ulcer",
            "keratosis", "sclerosis", "lichenification"]
DERIVED = ["elderly_patient", "lesion_change", "pigmented_no_keratosis"]

# Recorded only AFTER the specialist has made the diagnosis. They restate the label
# or the treatment chosen for it, so a model that sees them is not predicting.
DIAGNOSTIC_FLAGS = ["malignant", "benign", "infectious", "other"]
TREATMENT = ["systemic_antibiotic", "topical_antibiotic", "systemic_antifungal",
             "topical_antifungal", "antihistamine", "antiparasitic", "complementary_exam",
             "systemic_corticosteroid", "topical_corticosteroid", "care_instructions",
             "dermatoscopy", "referral", "sunscreen", "phototherapy", "other_topical",
             "other_systemic", "prescription", "procedure", "tacrolimus"]

TEXT_COLUMNS = ["clinical_history", "specialist_notes", "suggested_conduct"]

# "leak_free" is what the app uses. "all_columns" feeds every column drawn in the
# workflow, and is trained only so the effect of the leakage can be reported.
PROFILES = {
    "leak_free": {"binary": HISTORY + SYMPTOMS + DERIVED,
                  "text": ["clinical_history", "specialist_notes"]},
    "all_columns": {"binary": HISTORY + SYMPTOMS + DERIVED + TREATMENT + DIAGNOSTIC_FLAGS,
                    "text": TEXT_COLUMNS},
}
