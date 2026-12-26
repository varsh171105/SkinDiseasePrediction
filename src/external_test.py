"""Cross-dataset test: how well does the system do on patients from another service?

outputs/external_test.json keeps two entries:
  dermatonet_only  model trained without PAD-UFES-20, tested on all of it (python -m src.external_test --no-pad)
  combined         model trained on both, tested on the PAD-UFES-20 patients that were held out
"""
import argparse
import json

import joblib
import numpy as np
import pandas as pd

from . import clinical_model, config as C, fusion as F, image_model, pad_ufes


def image_vectors(model, photos):
    return np.concatenate([image_model.predict_images(model, photos[i:i + 64])
                           for i in range(0, len(photos), 64)])


def evaluate(df, vectors, models):
    """Metrics with photos only, and with the few clinical answers this dataset has."""
    from .predict import clinical_row
    y = df["label"].to_numpy()
    rows = pd.concat([clinical_row(pad_ufes.clinical_form(r)) for _, r in df.iterrows()])
    clinical = models["clinical"].predict_proba(rows[clinical_model.columns("leak_free")])
    out = {"photos": len(df), "patients": int(df["patient_id"].nunique())}
    for key, inputs in [("image", [vectors]), ("image+clinical", [vectors, clinical])]:
        part = models["fusion"][tuple(key.split("+"))]
        p = part["model"].predict_proba(inputs)
        cancer = np.isin(y, F.MALIGNANT_IDX)
        flagged = p[:, F.MALIGNANT_IDX].sum(1) >= part["threshold"]
        out[key] = {**F.scores(y, p), "ci95": patient_bootstrap(df, y, p),
                    "cancer_sensitivity": float(flagged[cancer].mean()),
                    "cancer_specificity": float((~flagged[~cancer]).mean()),
                    "recall": {n: float((p.argmax(1)[y == i] == i).mean()) for i, n in enumerate(C.CLASS_NAMES)}}
    return out


def patient_bootstrap(df, y, p, n=500):
    """Resample patients, not photos: photos of one person are not independent."""
    rng = np.random.default_rng(C.SEED)
    groups = [np.asarray(g) for g in df.reset_index(drop=True).groupby("patient_id").indices.values()]
    right = p.argmax(1) == y
    acc = [right[np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])].mean()
           for _ in range(n)]
    return np.percentile(acc, [2.5, 97.5]).tolist()


def run(combined=True):
    df = pad_ufes.load()
    held_out = df["test"].to_numpy()
    vectors = image_vectors(image_model.load(), pad_ufes.images(df))
    models = {"clinical": joblib.load(C.MODELS / "clinical_random_forest.joblib"),
              "fusion": joblib.load(C.MODELS / "fusion.joblib")}
    own = json.loads((C.OUTPUTS / "metrics.json").read_text())["profiles"]["leak_free"]
    fused = own["fusion"]["+".join(C.MODALITIES)]
    entry = {"pad_held_out": evaluate(df[held_out], vectors[held_out], models),
             "dermatonet_test": {"image": own["single"]["image"]["test"],
                                 "all_inputs": fused[fused["chosen"]]["test"]}}
    if not combined:                # only fair to use every patient if none was trained on
        entry["pad_all"] = evaluate(df, vectors, models)
    path = C.OUTPUTS / "external_test.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    results["combined" if combined else "dermatonet_only"] = entry
    path.write_text(json.dumps(results, indent=1, default=float))
    return entry


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-pad", action="store_true", help="the saved model was trained on DermatoNet only")
    print(json.dumps(run(combined=not ap.parse_args().no_pad), indent=1, default=float))
