"""One case in, everything the results screen needs out."""
import joblib
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError

from . import clinical_model, config as C, gradcam, image_model, text_model
from .fusion import trust
from .recommendation import recommend


class InvalidInput(ValueError):
    """The 'No' branch of 'Valid data and image available?'."""


def clinical_row(form):
    """Turn form answers into the columns the Random Forest was trained on.

    1 is yes and 0 is no. An answer that is left out is "not known", which is not the same as no.
    """
    columns = clinical_model.columns("leak_free")
    row = {c: np.nan for c in columns}
    unknown = set(form) - set(row)
    if unknown:
        raise InvalidInput(f"Unknown clinical fields: {sorted(unknown)}")
    row.update({k: v for k, v in form.items() if v is not None})
    age = row["age"]
    if not pd.isna(age) and not 0 < age <= 120:
        raise InvalidInput("Age must be between 1 and 120.")
    return clinical_model.derive(pd.DataFrame([row], columns=columns).astype(
        {c: object if c in C.CATEGORICAL else float for c in columns}))


class SkinDiseasePipeline:
    def __init__(self):
        self.image_model = image_model.load()
        self.cam_model = gradcam.make(self.image_model)
        self.clinical = joblib.load(C.MODELS / "clinical_random_forest.joblib")
        self.text = joblib.load(C.MODELS / "text_tfidf_logreg.joblib")
        self.fusion = joblib.load(C.MODELS / "fusion.joblib")

    def predict(self, image, clinical=None, text=None):
        """image: path, file object or PIL image. clinical: dict or None. text: str or None."""
        try:
            photo = image_model.load_image(image)
        except (UnidentifiedImageError, OSError) as err:
            raise InvalidInput("The image could not be read. Use a JPG or PNG photo.") from err
        if photo.std() < 3:
            raise InvalidInput("The image is blank. Take the photo again.")

        vectors = {"image": image_model.predict_images(self.image_model, photo[None])}
        row = clinical_row(clinical or {})
        if clinical_model.known_share(row)[0] > 0:
            vectors["clinical"] = self.clinical.predict_proba(row)
        cleaned = text_model.clean(text) if text else ""
        if cleaned:
            vectors["text"] = self.text.predict_proba([cleaned])

        subset = tuple(m for m in C.MODALITIES if m in vectors)
        fusion = self.fusion[subset]
        p = fusion["model"].predict_proba(list(vectors.values()), trust(subset, row))[0]
        top = int(p.argmax())
        cam = gradcam.heatmap(self.cam_model, self.image_model.get_layer("image_probs"), photo, top)
        probabilities = dict(zip(C.CLASS_NAMES, map(float, p)))
        return {"category": C.CLASS_NAMES[top], "confidence": float(p[top]),
                "probabilities": probabilities,
                "branches": {m: dict(zip(C.CLASS_NAMES, map(float, v[0]))) for m, v in vectors.items()},
                "photo": Image.fromarray(photo), "heatmap": cam,
                "overlay": Image.fromarray(gradcam.overlay(photo, cam)),
                "recommendation": recommend(probabilities, clinical, fusion["threshold"])}
