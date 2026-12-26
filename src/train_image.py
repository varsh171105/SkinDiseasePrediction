"""Train EfficientNet-B0: 5-fold out-of-fold feature vectors, then a refit on all dev data.

If PAD-UFES-20 is present (data/pad_ufes), its training patients are added to every fold.
Validation folds and the test set stay DermatoNet only, so scores remain comparable.
"""
import argparse
import time

import numpy as np

from . import config as C, image_model as I, pad_ufes
from .data_validation import load_clean


def run(use_pad=True, tag=""):
    """tag: write experimental results next to the real ones instead of replacing them."""
    df = load_clean()
    y, fold = df["label"].to_numpy(), df["fold"].to_numpy()
    C.MODELS.mkdir(exist_ok=True)
    t = time.time()
    own = I.cache_stem(I.load_images(df))
    cache, labels, extra = own, y, np.array([], dtype=int)
    if use_pad and pad_ufes.available():
        pad = pad_ufes.load()
        train = ~pad["test"].to_numpy()
        more = I.cache_stem(pad_ufes.images(pad)[train], "pad_ufes")
        cache, labels = I.Stacked(own, more), np.concatenate([y, pad["label"].to_numpy()[train]])
        extra = np.arange(len(df), len(labels))
    print(f"stem cached in {time.time() - t:.0f}s, {len(extra)} extra photos", flush=True)

    probs = np.zeros((len(df), len(C.CLASS_NAMES)), dtype=np.float32)
    for k in range(C.N_FOLDS):
        val = np.flatnonzero(fold == k)
        index = np.concatenate([np.flatnonzero((fold >= 0) & (fold != k)), extra])
        _, top = I.fit(cache, index, labels, seed=C.SEED + k)
        probs[val] = I.predict_cached(top, own, val)
        print(f"fold {k}: accuracy {(probs[val].argmax(1) == y[val]).mean():.3f} "
              f"({time.time() - t:.0f}s)", flush=True)

    full, top = I.fit(cache, np.concatenate([np.flatnonzero(fold >= 0), extra]), labels)
    test = np.flatnonzero(fold == -1)
    probs[test] = I.predict_cached(top, own, test)
    I.save(full, tag)
    np.save(C.OUTPUTS / f"image_feature_vector{tag}.npy", probs)
    print(f"image model saved ({time.time() - t:.0f}s)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", default="")
    ap.add_argument("--no-pad", action="store_true", help="train on DermatoNet only")
    a = ap.parse_args()
    run(use_pad=not a.no_pad, tag=a.tag)
