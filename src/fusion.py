"""Workflow: Multimodal Fusion (late fusion) -> Predict Skin Disease Category.

Each branch gives a 6-value class-probability vector. Two late-fusion methods are compared:
  concat    join the vectors and train a logistic regression on them
  weighted  weighted average of the vectors
The better one on cross-validated development data is kept. The test set is not used to choose.

The clinical vector counts for less when the form is only partly filled in (see `trust`).
"""
import itertools
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, log_loss, roc_auc_score)

from . import clinical_model, config as C, text_model
from .data_validation import load_clean

# The image is always required; the app falls back to these when a form is left empty.
SUBSETS = [("image",), ("image", "clinical"), ("image", "text"), ("image", "clinical", "text")]
MALIGNANT_IDX = [C.CLASS_NAMES.index(c) for c in C.MALIGNANT]
TARGET_SENSITIVITY = 0.95
# Example of a short form: what a patient can answer without a doctor (also what PAD-UFES-20 has).
SHORT_FORM = ["age", "gender", "itch", "pain", "bleeding", "worsening"]


def trust(subset, clinical_rows):
    """Weight multiplier per case and branch: 1, or sqrt(share of the form filled in) for clinical.

    The square root did best of 0.5, 1 and 2 as exponents on development data.
    """
    t = np.ones((len(clinical_rows), len(subset)))
    if "clinical" in subset:
        t[:, subset.index("clinical")] = np.sqrt(clinical_model.known_share(clinical_rows))
    return t


class ConcatFusion:
    def fit(self, vectors, y):
        self.average = [v.mean(0) for v in vectors]
        self.model = LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced").fit(
            self._join(vectors), y)
        return self

    def predict_proba(self, vectors, trust=None):
        if trust is not None:          # less trust pulls a vector towards the average one
            vectors = [t[:, None] * v + (1 - t[:, None]) * a
                       for t, v, a in zip(trust.T, vectors, self.average)]
        return self.model.predict_proba(self._join(vectors))

    @staticmethod
    def _join(vectors):
        return np.log(np.clip(np.hstack(vectors), 1e-4, 1))


class WeightedFusion:
    def fit(self, vectors, y):
        steps = np.arange(0, 1.01, 0.05)
        grid = [w for w in itertools.product(steps, repeat=len(vectors)) if abs(sum(w) - 1) < 1e-6]
        self.weights = max(grid, key=lambda w: f1_score(y, self._mix(vectors, w).argmax(1),
                                                        average="macro"))
        # Averaging flattens probabilities, so the raw maximum understates how often the model
        # is right. One sharpening exponent restores that without changing any prediction.
        mix = self._mix(vectors, self.weights)
        self.sharpness = min(np.arange(0.5, 4.01, 0.1),
                             key=lambda g: log_loss(y, self._sharpen(mix, g), labels=range(mix.shape[1])))
        return self

    def predict_proba(self, vectors, trust=None):
        w = np.asarray(self.weights)
        if trust is not None:
            w = w * trust
            unusable = w.sum(1) == 0       # all the weight sat on a branch that cannot be trusted
            w[unusable] = trust[unusable]
            w = (w / w.sum(1, keepdims=True)).T[:, :, None]
        return self._sharpen(self._mix(vectors, w), self.sharpness)

    @staticmethod
    def _sharpen(p, g):
        q = np.clip(p, 1e-6, 1) ** g
        return q / q.sum(1, keepdims=True)

    @staticmethod
    def _mix(vectors, w):
        return sum(a * v for a, v in zip(w, vectors))


METHODS = {"concat": ConcatFusion, "weighted": WeightedFusion}


def scores(y, p):
    pred = p.argmax(1)
    return {"accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, average="macro"),
            "macro_auroc": roc_auc_score(y, p, multi_class="ovr", average="macro")}


def calibration_error(y, p, bins=10):
    """Average gap between the confidence shown and how often it was right."""
    conf, right = p.max(1), p.argmax(1) == y
    b = np.minimum((conf * bins).astype(int), bins - 1)
    return float(sum(abs(right[b == i].mean() - conf[b == i].mean()) * (b == i).mean()
                     for i in np.unique(b)))


def bootstrap(y, p, n=1000):
    rng = np.random.default_rng(C.SEED)
    acc, f1 = [], []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        acc.append(accuracy_score(y[i], p[i].argmax(1)))
        f1.append(f1_score(y[i], p[i].argmax(1), average="macro"))
    return {"accuracy": np.percentile(acc, [2.5, 97.5]).tolist(),
            "macro_f1": np.percentile(f1, [2.5, 97.5]).tolist()}


def branch_vectors(df, module, profile):
    """Out-of-fold vectors for dev rows; vectors from the dev-trained model for test rows."""
    X, y, fold = module.inputs(df, profile), df["label"].to_numpy(), df["fold"].to_numpy()
    make = (lambda: module.build(profile)) if module is clinical_model else module.build
    out = np.zeros((len(df), len(C.CLASS_NAMES)))
    for k in range(C.N_FOLDS):
        tr, va = (fold >= 0) & (fold != k), fold == k
        out[va] = make().fit(X[tr], y[tr]).predict_proba(X[va])
    final = make().fit(X[fold >= 0], y[fold >= 0])
    out[fold == -1] = final.predict_proba(X[fold == -1])
    return out, final


def cross_fuse(method, vectors, y, fold, trust):
    p = np.zeros_like(vectors[0], dtype=float)
    for k in np.unique(fold):
        tr, va = fold != k, fold == k
        p[va] = METHODS[method]().fit([v[tr] for v in vectors], y[tr]).predict_proba(
            [v[va] for v in vectors], trust[va])
    return p


def cancer_alert(y, p, cut):
    cancer, flagged = np.isin(y, MALIGNANT_IDX), p[:, MALIGNANT_IDX].sum(1) >= cut
    return {"threshold": cut, "sensitivity": float(flagged[cancer].mean()),
            "specificity": float((~flagged[~cancer]).mean()),
            "missed": int((cancer & ~flagged).sum()), "cancers": int(cancer.sum())}


def malignancy_threshold(y, p):
    """Highest cut-off on P(any cancer) that still catches 95% of cancers in dev data."""
    cancer = np.isin(y, MALIGNANT_IDX)
    return float(np.quantile(p[cancer][:, MALIGNANT_IDX].sum(1), 1 - TARGET_SENSITIVITY))


def short_form(form, y, V, clin_model, fused_models):
    """Test scores when only the SHORT_FORM answers are known."""
    known = np.tile(np.isin(clinical_model.answers(form), SHORT_FORM), (len(form), 1))
    short = clinical_model.hide(form, known)
    V = {**V, "clinical": clin_model.predict_proba(short)}
    out = {"answers": SHORT_FORM}
    for subset in SUBSETS:
        if "clinical" in subset:
            f = fused_models[subset]
            p = f["model"].predict_proba([V[m] for m in subset], trust(subset, short))
            out["+".join(subset)] = {**scores(y, p), "calibration_error": calibration_error(y, p),
                                     "cancer_alert": cancer_alert(y, p, f["threshold"])}
    return out


def run():
    df = load_clean()
    y, fold = df["label"].to_numpy(), df["fold"].to_numpy()
    dev, test = fold >= 0, fold == -1
    image = np.load(C.OUTPUTS / "image_feature_vector.npy")
    results = {"n_dev": int(dev.sum()), "n_test": int(test.sum()), "profiles": {}}

    for profile in C.PROFILES:
        clin, clin_model = branch_vectors(df, clinical_model, profile)
        text, txt_model = branch_vectors(df, text_model, profile)
        V = {"image": image, "clinical": clin, "text": text}
        form = clinical_model.inputs(df, profile)
        res = {"single": {m: {"dev_cv": scores(y[dev], V[m][dev]), "test": scores(y[test], V[m][test])}
                          for m in C.MODALITIES}, "fusion": {}}
        fused_models = {}
        for subset in SUBSETS:
            vd, vt = [V[m][dev] for m in subset], [V[m][test] for m in subset]
            T = trust(subset, form)
            cv = {m: cross_fuse(m, vd, y[dev], fold[dev], T[dev]) for m in METHODS}
            best = max(cv, key=lambda m: scores(y[dev], cv[m])["macro_f1"])
            models = {m: METHODS[m]().fit(vd, y[dev]) for m in METHODS}
            key = "+".join(subset)
            res["fusion"][key] = {"chosen": best, **{
                m: {"dev_cv": scores(y[dev], cv[m]), "test": scores(y[test], models[m].predict_proba(vt, T[test]))}
                for m in METHODS}}
            fused_models[subset] = {"method": best, "model": models[best],
                                    "threshold": malignancy_threshold(y[dev], cv[best])}
        res["weights"] = {m: round(float(w), 2) for m, w in zip(C.MODALITIES, models["weighted"].weights)}

        p = fused_models[SUBSETS[-1]]["model"].predict_proba([V[m][test] for m in C.MODALITIES],
                                                             trust(SUBSETS[-1], form[test]))
        res["test_ci95"] = bootstrap(y[test], p)
        res["calibration_error"] = calibration_error(y[test], p)
        res["per_class"] = classification_report(y[test], p.argmax(1), target_names=C.CLASS_NAMES,
                                                 output_dict=True, zero_division=0)
        res["confusion"] = confusion_matrix(y[test], p.argmax(1)).tolist()
        res["cancer_alert"] = cancer_alert(y[test], p, fused_models[SUBSETS[-1]]["threshold"])
        res["short_form"] = short_form(form[test], y[test], {m: V[m][test] for m in V}, clin_model, fused_models)
        results["profiles"][profile] = res

        if profile == "leak_free":
            joblib.dump(clin_model, C.MODELS / "clinical_random_forest.joblib", compress=3)
            joblib.dump(txt_model, C.MODELS / "text_tfidf_logreg.joblib", compress=3)
            joblib.dump(fused_models, C.MODELS / "fusion.joblib", compress=3)
            for m in C.MODALITIES:
                pd.DataFrame(V[m], columns=C.CLASS_NAMES).round(5).assign(
                    img_id=df["img_id"], fold=fold).to_csv(C.OUTPUTS / f"{m}_feature_vector.csv", index=False)

    (C.OUTPUTS / "metrics.json").write_text(json.dumps(results, indent=1, default=float))
    return results


if __name__ == "__main__":
    from src import fusion      # pickle the classes as src.fusion.*, not __main__.*
    r = fusion.run()
    for name, res in r["profiles"].items():
        print("==", name, "weights", res["weights"], "CI", res["test_ci95"], res["cancer_alert"])
        for m, s in res["single"].items():
            print(f"  {m:20s} cv {s['dev_cv']['accuracy']:.3f}/{s['dev_cv']['macro_f1']:.3f}"
                  f"  test {s['test']['accuracy']:.3f}/{s['test']['macro_f1']:.3f}")
        for key, f in res["fusion"].items():
            for m in METHODS:
                print(f"  {key + ' ' + m:34s} cv {f[m]['dev_cv']['accuracy']:.3f}/{f[m]['dev_cv']['macro_f1']:.3f}"
                      f"  test {f[m]['test']['accuracy']:.3f}/{f[m]['test']['macro_f1']:.3f}"
                      f"  auc {f[m]['test']['macro_auroc']:.3f}{'  <- chosen' if f['chosen'] == m else ''}")
