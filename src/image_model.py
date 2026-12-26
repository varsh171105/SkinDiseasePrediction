"""Workflow, image branch: Image Preprocessing -> EfficientNet-B0 -> image feature vector.

EfficientNet-B0 is pre-trained on ImageNet. Its early blocks are frozen and the last two
stages are fine-tuned. Because the frozen part never changes, its output is computed once
per augmented view and cached, which makes cross-validation practical on a laptop CPU.
"""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
try:                                  # python.org builds on macOS ship without CA certificates
    import certifi
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
except ImportError:
    pass

import keras
import numpy as np
import tensorflow as tf
from PIL import Image

from . import config as C

CUT = "block5c_add"                   # everything up to here stays frozen
N_AUG = 8                             # random views per image, besides clean and mirrored
EPOCHS = 12
BATCH = 32
LR = 5e-4
MODEL_FILE = C.MODELS / "image_efficientnetb0.keras"


def load_image(source):
    """RGB, 224x224, pixel range 0-255.

    Keras' EfficientNet scales and normalises inside the network, so dividing by 255
    here as well would feed it almost black images.
    """
    img = source if isinstance(source, Image.Image) else Image.open(source)
    return np.asarray(img.convert("RGB").resize((C.IMG_SIZE, C.IMG_SIZE), Image.BILINEAR),
                      dtype=np.uint8)


def load_images(df):
    from .data_validation import image_path
    return np.stack([load_image(image_path(r)) for _, r in df.iterrows()])


def backbone():
    return keras.applications.EfficientNetB0(include_top=False, weights="imagenet",
                                             input_shape=(C.IMG_SIZE, C.IMG_SIZE, 3))


def embeddings(images):
    """ImageNet embeddings, used to spot copies of the same photo."""
    net = backbone()
    model = keras.Model(net.input, keras.layers.GlobalAveragePooling2D()(net.output))
    E = model.predict(images, batch_size=64, verbose=0)
    return E / np.linalg.norm(E, axis=1, keepdims=True)


def build():
    """Return (full model, frozen stem, trainable top). They share the same layers."""
    base = keras.applications.EfficientNetB0(include_top=False, weights="imagenet",
                                             input_shape=(C.IMG_SIZE, C.IMG_SIZE, 3))
    cut = base.get_layer(CUT)
    start = base.layers.index(cut) + 1
    for layer in base.layers[:start]:
        layer.trainable = False
    for layer in base.layers[start:]:
        # Batch statistics from a few hundred photos are noisier than ImageNet's.
        layer.trainable = not isinstance(layer, keras.layers.BatchNormalization)
    x = keras.layers.GlobalAveragePooling2D(name="image_embedding")(base.output)
    x = keras.layers.Dropout(0.4)(x)
    out = keras.layers.Dense(len(C.CLASS_NAMES), activation="softmax", name="image_probs")(x)
    return (keras.Model(base.input, out), keras.Model(base.input, cut.output),
            keras.Model(cut.output, out))


def augmenter():
    return keras.Sequential([
        keras.layers.RandomFlip("horizontal_and_vertical"),
        keras.layers.RandomRotation(0.15, fill_mode="reflect"),
        keras.layers.RandomZoom((-0.25, 0.1), fill_mode="reflect"),
        keras.layers.RandomContrast(0.2),
        keras.layers.RandomBrightness(0.1),
    ])


class Stacked:
    """Several cached datasets behind one row index, without copying them into memory."""

    def __init__(self, *parts):
        self.parts = parts
        self.starts = np.cumsum([0] + [len(p) for p in parts])
        self.shape = (int(self.starts[-1]), *parts[0].shape[1:])

    def __getitem__(self, key):
        i, view = key
        k = int(np.searchsorted(self.starts, i, side="right")) - 1
        return self.parts[k][i - self.starts[k], view]


def cache_stem(images, name="dermatonet"):
    """Stem output for view 0 (clean), view 1 (mirrored) and N_AUG random views."""
    C.CACHE.mkdir(parents=True, exist_ok=True)
    path = C.CACHE / f"stem_{CUT}_{name}_{len(images)}x{N_AUG + 2}.npy"
    if path.exists():
        return np.load(path, mmap_mode="r")
    keras.utils.set_random_seed(C.SEED)
    _, stem, _ = build()
    augment = augmenter()
    run = tf.function(lambda x: stem(x, training=False))
    tmp = path.with_suffix(".part.npy")
    out = np.lib.format.open_memmap(tmp, "w+", np.float16,
                                    (len(images), N_AUG + 2, *stem.output_shape[1:]))
    for i in range(0, len(images), 64):
        x = tf.cast(images[i:i + 64], tf.float32)
        views = [x, x[:, :, ::-1]] + [augment(x, training=True) for _ in range(N_AUG)]
        for v, view in enumerate(views):
            out[i:i + 64, v] = run(view).numpy()
    out.flush()
    tmp.rename(path)
    return np.load(path, mmap_mode="r")


class Views(keras.utils.PyDataset):
    """Each epoch shows every training image once, as a randomly chosen cached view."""

    def __init__(self, cache, index, labels, seed):
        super().__init__()
        self.cache, self.index, self.labels = cache, np.asarray(index), np.asarray(labels)
        self.rng = np.random.default_rng(seed)
        n = np.bincount(self.labels[self.index], minlength=len(C.CLASS_NAMES))
        self.weight = len(self.index) / (len(n) * n)
        self.on_epoch_end()

    def on_epoch_end(self):
        self.order = self.rng.permutation(self.index)
        self.view = self.rng.integers(0, self.cache.shape[1], len(self.order))

    def __len__(self):
        return int(np.ceil(len(self.order) / BATCH))

    def __getitem__(self, b):
        s = slice(b * BATCH, (b + 1) * BATCH)
        rows, y = self.order[s], self.labels[self.order[s]]
        x = np.stack([self.cache[i, v] for i, v in zip(rows, self.view[s])]).astype(np.float32)
        return x, np.eye(len(C.CLASS_NAMES), dtype=np.float32)[y], self.weight[y].astype(np.float32)


def save(full, tag=""):
    """Save the architecture too. Keras adds an extra input-scaling layer when EfficientNet is
    built with ImageNet weights, so weights loaded into a plain rebuild see wrongly scaled photos."""
    full.save(MODEL_FILE.with_stem(MODEL_FILE.stem + tag))


def load():
    return keras.models.load_model(MODEL_FILE, compile=False)


def fit(cache, index, labels, seed=C.SEED, epochs=EPOCHS):
    keras.utils.set_random_seed(seed)
    full, _, top = build()
    data = Views(cache, index, labels, seed)
    steps = len(data) * epochs
    lr = keras.optimizers.schedules.CosineDecay(LR / 20, steps - len(data), warmup_target=LR,
                                                warmup_steps=len(data))
    top.compile(keras.optimizers.AdamW(lr, weight_decay=1e-3),
                keras.losses.CategoricalCrossentropy(label_smoothing=0.1))
    top.fit(data, epochs=epochs, verbose=0)
    return full, top


def predict_cached(top, cache, index):
    """Average of the clean and the mirrored view."""
    index = np.asarray(index)
    p = [top.predict(np.asarray(cache[index, v], dtype=np.float32), batch_size=64, verbose=0)
         for v in (0, 1)]
    return np.mean(p, axis=0)


def predict_images(full, images):
    x = np.asarray(images, dtype=np.float32)
    return (full.predict(x, verbose=0) + full.predict(x[:, :, ::-1], verbose=0)) / 2
