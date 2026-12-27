"""PAD-UFES-20: a second, independent dataset with the same six conditions.

2,298 phone photos of 1,373 patients (Pacheco et al., 2020, CC BY 4.0,
https://data.mendeley.com/datasets/zr7vgbcyr2). Used in two ways:
  * to test the DermatoNet model on patients from another service (cross-dataset test);
  * to give the image branch more training photos.

Only the photos are used for training. This dataset has no clinical text, lacks most of the
clinical findings, and its missing answers follow the diagnosis (patients without a biopsy
have none recorded), so a clinical model trained on it would learn "not recorded = harmless".
"""
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from . import config as C, image_model

TO_ICD = {"MEL": "C43", "BCC": "C44-BCC", "SCC": "C44-SCC", "NEV": "D22", "ACK": "L57.0", "SEK": "L82"}


def available():
    return (C.PAD_DIR / "metadata.csv").exists()


def load():
    df = pd.read_csv(C.PAD_DIR / "metadata.csv")
    found = {f: Path(folder) / f for folder, _, files in os.walk(C.PAD_DIR, followlinks=True) for f in files}
    df["path"] = df["img_id"].map(found)
    missing = int(df["path"].isna().sum())
    if missing:
        print(f"PAD-UFES-20: {missing} photos listed but not found, skipped")
    df = df.dropna(subset=["path"]).reset_index(drop=True)
    df["label"] = df["diagnostic"].map(TO_ICD).map(C.ICD_CODES.index)
    # One fifth of the PATIENTS is held out, so no person is in both training and test.
    split = StratifiedGroupKFold(5, shuffle=True, random_state=C.SEED)
    _, test = next(split.split(df, df["label"], df["patient_id"]))
    df["test"] = False
    df.loc[test, "test"] = True
    return df


def images(df):
    """Photos at 224x224, cached because the originals are large PNG files."""
    C.CACHE.mkdir(parents=True, exist_ok=True)
    path = C.CACHE / f"pad_ufes_{len(df)}.npy"
    if not path.exists():
        with ThreadPoolExecutor(6) as pool:
            np.save(path, np.stack(list(pool.map(image_model.load_image, df["path"]))))
    return np.load(path)


def clinical_form(row):
    """The answers this dataset shares with the app's form."""
    def answer(*cols):
        given = {str(row[c]) for c in cols}
        return 1 if "True" in given else 0 if given == {"False"} else None      # None: not known
    form = {"age": float(row["age"]), "itch": answer("itch"), "pain": answer("hurt"),
            "bleeding": answer("bleed"), "worsening": answer("grew", "changed")}
    if isinstance(row["gender"], str):
        form["gender"] = {"FEMALE": "FEMININO", "MALE": "MASCULINO"}[row["gender"]]
    return form
