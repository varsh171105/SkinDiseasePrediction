"""Workflow: Load dataset -> Data Validation and Cleaning -> 'Valid data and image available?'

Invalid records are removed and every removal is written to outputs/validation_log.csv.
"""
import hashlib

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedKFold, train_test_split

from . import config as C, image_model

# Two files are the same photo when BOTH scores are high: ImageNet embedding similarity and
# correlation of 32x32 grey thumbnails. Set by looking at the 130 closest pairs: it catches
# recropped and recoloured copies that a SHA-256 check misses, without merging lookalikes.
SAME_EMBEDDING, SAME_THUMBNAIL = 0.89, 0.78


def image_path(row):
    return C.IMAGE_DIR / row["icd_code"] / row["img_id"]


def _thumbnail(img):
    t = np.asarray(img.convert("L").resize((32, 32), Image.BILINEAR), dtype=np.float32).ravel()
    t -= t.mean()
    return t / (np.linalg.norm(t) + 1e-6)


def _components(n, pairs):
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in pairs:
        parent[find(a)] = find(b)
    return np.array([find(i) for i in range(n)])


def load_raw():
    meta = pd.read_csv(C.METADATA_CSV)
    text = pd.read_csv(C.ENGLISH_TEXT_CSV)
    if len(meta) != len(text):
        raise ValueError(f"metadata has {len(meta)} rows but the English text has {len(text)}")
    # Keep the original text next to its translation; the models read the English columns.
    for col in C.TEXT_COLUMNS:
        meta[col] = text[col].fillna("")
    return meta


def validate(meta):
    """Return (clean dataframe, log of removed or repaired records)."""
    log, thumbs, hashes, ok = [], {}, {}, []

    def note(img_id, action, reason):
        log.append({"img_id": img_id, "action": action, "reason": reason})

    for i, row in meta.iterrows():
        path = image_path(row)
        if row["icd_code"] not in C.ICD_CODES:
            note(row["img_id"], "removed", f"unknown class {row['icd_code']}")
        elif not path.exists():
            note(row["img_id"], "removed", "image file missing")
        else:
            try:
                with Image.open(path) as img:
                    thumbs[i] = _thumbnail(img.convert("RGB"))
                hashes[i] = hashlib.sha256(path.read_bytes()).hexdigest()
                ok.append(i)
            except Exception as err:  # unreadable or truncated image
                note(row["img_id"], "removed", f"image unreadable ({type(err).__name__})")

    # Same photo filed more than once, byte-identical or recropped/recoloured.
    T = np.stack([thumbs[i] for i in ok])
    E = image_model.embeddings(image_model.load_images(meta.loc[ok]))
    a, b = np.where(np.triu((E @ E.T > SAME_EMBEDDING) & (T @ T.T > SAME_THUMBNAIL), 1))
    h = pd.Series([hashes[i] for i in ok])
    exact = [(g[0], j) for g in h.groupby(h).groups.values() for j in g[1:]]
    group = _components(len(ok), list(zip(a, b)) + exact)
    clean = meta.loc[ok].assign(_group=group)

    keep = []
    for _, g in clean.groupby("_group", sort=False):
        labels = sorted(g["icd_code"].unique())
        if len(labels) > 1:      # the same photo cannot carry two diagnoses
            for img_id in g["img_id"]:
                note(img_id, "removed", "same photo has conflicting labels: " + ", ".join(labels))
        else:
            keep.append(g.index[0])
            for img_id in g["img_id"].iloc[1:]:
                note(img_id, "removed", f"duplicate photo of {g['img_id'].iloc[0]}")
    clean = clean.loc[sorted(keep)].drop(columns="_group").reset_index(drop=True)

    # 10 of the 18 age-0 records are cancers or sun-damage lesions seen in older adults,
    # so 0 is read as "not recorded" instead of as an infant.
    zero = clean["age"].eq(0)
    for img_id in clean.loc[zero, "img_id"]:
        note(img_id, "repaired", "age 0 treated as missing")
    clean["age"] = clean["age"].astype(float).mask(zero)
    clean.loc[zero, "elderly_patient"] = 0

    clean["label"] = clean["icd_code"].map(C.ICD_CODES.index)
    return clean, pd.DataFrame(log, columns=["img_id", "action", "reason"])


def add_split(df):
    """fold = -1 for the held-out test set, 0..4 for the cross-validation folds."""
    dev, test = train_test_split(df.index, test_size=C.TEST_FRACTION,
                                 stratify=df["label"], random_state=C.SEED)
    df["fold"] = -1
    dev = np.sort(dev)
    folds = StratifiedKFold(C.N_FOLDS, shuffle=True, random_state=C.SEED)
    for k, (_, val) in enumerate(folds.split(dev, df.loc[dev, "label"])):
        df.loc[dev[val], "fold"] = k
    return df


def run():
    C.OUTPUTS.mkdir(exist_ok=True)
    raw = load_raw()
    clean, log = validate(raw)
    clean = add_split(clean)
    clean.to_csv(C.OUTPUTS / "clean_metadata.csv", index=False)
    log.to_csv(C.OUTPUTS / "validation_log.csv", index=False)
    print(f"Loaded {len(raw)} records, kept {len(clean)}")
    print(log.assign(kind=log["reason"].str.split(":| of ", regex=True).str[0])
             .groupby(["action", "kind"]).size().to_string())
    print(clean.assign(split=np.where(clean["fold"] < 0, "test", "dev"))
               .groupby(["diagnosis", "split"]).size().unstack().to_string())
    return clean


def load_clean():
    df = pd.read_csv(C.OUTPUTS / "clean_metadata.csv")
    df[C.TEXT_COLUMNS] = df[C.TEXT_COLUMNS].fillna("")
    return df
