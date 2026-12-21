"""Train EfficientNet-B0: 5-fold out-of-fold feature vectors, then a refit on all dev data."""
import time

import numpy as np

from . import config as C, image_model as I
from .data_validation import load_clean


def run():
    df = load_clean()
    y, fold = df["label"].to_numpy(), df["fold"].to_numpy()
    C.MODELS.mkdir(exist_ok=True)
    t = time.time()
    cache = I.cache_stem(I.load_images(df))
    print(f"stem cached in {time.time() - t:.0f}s", flush=True)

    probs = np.zeros((len(df), len(C.CLASS_NAMES)), dtype=np.float32)
    for k in range(C.N_FOLDS):
        val = np.flatnonzero(fold == k)
        _, top = I.fit(cache, np.flatnonzero((fold >= 0) & (fold != k)), y, seed=C.SEED + k)
        probs[val] = I.predict_cached(top, cache, val)
        print(f"fold {k}: accuracy {(probs[val].argmax(1) == y[val]).mean():.3f} "
              f"({time.time() - t:.0f}s)", flush=True)

    full, top = I.fit(cache, np.flatnonzero(fold >= 0), y)
    test = np.flatnonzero(fold == -1)
    probs[test] = I.predict_cached(top, cache, test)
    I.save(full)
    np.save(C.OUTPUTS / "image_feature_vector.npy", probs)
    print(f"image model saved ({time.time() - t:.0f}s)", flush=True)


if __name__ == "__main__":
    run()
