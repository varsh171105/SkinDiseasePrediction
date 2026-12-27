import numpy as np
import pytest
from PIL import Image

from src import config as C, fusion, recommendation, text_model
from src.data_validation import _components
from src.predict import InvalidInput, clinical_row


def probs(**kw):
    p = {c: 0.0 for c in C.CLASS_NAMES}
    p.update({k.replace("_", " "): v for k, v in kw.items()})
    return p


def test_feature_groups_cover_every_metadata_flag_once():
    flags = C.HISTORY + C.SYMPTOMS + C.DERIVED + C.TREATMENT + C.DIAGNOSTIC_FLAGS
    assert len(flags) == len(set(flags)) == 7 + 48 + 3 + 4
    leak_free = C.PROFILES["leak_free"]
    assert not set(leak_free["binary"]) & set(C.TREATMENT + C.DIAGNOSTIC_FLAGS)
    assert "suggested_conduct" not in leak_free["text"]


def test_negation_survives_cleaning():
    assert text_model.clean("initial_hypothesis_not_cancer") != text_model.clean("initial_hypothesis_cancer")
    assert "no" in text_model.clean("There is no bleeding").split()


def test_duplicate_groups_are_transitive():
    g = _components(4, [(0, 1), (1, 2)])
    assert g[0] == g[1] == g[2] != g[3]


def test_every_class_has_a_recommendation():
    assert set(recommendation.KNOWLEDGE) == set(C.CLASS_NAMES)


def test_benign_prediction_stays_calm_without_risk():
    r = recommendation.recommend(probs(Nevus=0.95), {}, 0.3)
    assert r["urgency_level"] == 0 and not r["escalation_reasons"]


@pytest.mark.parametrize("p, findings, level", [
    (dict(Nevus=0.7, Melanoma=0.25), {}, 3),
    (dict(Nevus=0.95), {"bleeding": 1}, 2),
    (dict(Seborrheic_Keratosis=0.95), {"immunosuppression": 1}, 2),
    (dict(Nevus=0.45, Seborrheic_Keratosis=0.45), {}, 1),
    (dict(Seborrheic_Keratosis=0.6, Basal_Cell_Carcinoma=0.4), {}, 2),
])
def test_safety_rules_raise_urgency(p, findings, level):
    r = recommendation.recommend(probs(**p), findings, 0.3)
    assert r["urgency_level"] == level and r["escalation_reasons"]


@pytest.mark.parametrize("p, findings", [
    (dict(Seborrheic_Keratosis=0.46, Melanoma=0.23), {}), (dict(Nevus=0.95), {"bleeding": 1})])
def test_a_warning_replaces_benign_reassurance(p, findings):
    r = recommendation.recommend(probs(**p), findings, 0.3)
    advice = " ".join([r["about"], *r["guidance"]]).lower()
    assert r["overridden"] and "see a dermatologist" in advice
    for phrase in ("no treatment", "almost all are harmless", "a harmless", "not contagious or cancerous"):
        assert phrase not in advice


def test_rules_never_lower_urgency():
    assert recommendation.recommend(probs(Melanoma=0.9), {"bleeding": 1}, 0.3)["urgency_level"] == 3


def test_clinical_form_derives_features_and_rejects_bad_input():
    row = clinical_row({"age": 70, "worsening": 1, "pigmentation": 1}).iloc[0]
    assert (row.elderly_patient, row.lesion_change) == (1, 1)
    assert np.isnan(row.itch) and np.isnan(row.pigmented_no_keratosis)      # not known is not "no"
    assert clinical_row({"pigmentation": 1, "keratosis": 0}).iloc[0].pigmented_no_keratosis == 1
    assert clinical_row({"pigmentation": 0}).iloc[0].pigmented_no_keratosis == 0
    with pytest.raises(InvalidInput):
        clinical_row({"age": 300})
    with pytest.raises(InvalidInput):
        clinical_row({"malignant": 1})


@pytest.mark.parametrize("method", fusion.METHODS)
def test_fusion_returns_probabilities(method):
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(6), 20)
    v = [rng.dirichlet(np.ones(6), 120) * 0.3 + np.eye(6)[y] * 0.7 for _ in range(3)]
    p = fusion.METHODS[method]().fit(v, y).predict_proba(v)
    assert np.allclose(p.sum(1), 1) and (p.argmax(1) == y).mean() > 0.95


@pytest.mark.parametrize("method", fusion.METHODS)
def test_a_branch_without_trust_changes_nothing(method):
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(6), 20)
    a, b = [rng.dirichlet(np.ones(6), 120) * 0.5 + np.eye(6)[y] * 0.5 for _ in range(2)]
    model = fusion.METHODS[method]().fit([a, b], y)
    no_trust = np.tile([1.0, 0.0], (120, 1))
    p, q = (model.predict_proba([a, other], no_trust) for other in (b, b[::-1]))
    assert np.allclose(p, q) and np.allclose(p.sum(1), 1)
    assert np.allclose(model.predict_proba([a, b]), model.predict_proba([a, b], np.ones((120, 2))))


def test_trust_follows_how_much_of_the_form_is_filled_in():
    shares = [fusion.trust(("image", "clinical"), clinical_row(f))[0] for f in (
        {}, {"age": 50}, {"age": 50, "itch": 0, "pain": 1})]
    assert [s[0] for s in shares] == [1, 1, 1] and shares[0][1] == 0 < shares[1][1] < shares[2][1] < 1


# --- need the trained models -----------------------------------------------------------
needs_models = pytest.mark.skipif(not (C.MODELS / "fusion.joblib").exists(), reason="models not trained")


@pytest.fixture(scope="module")
def pipe():
    from src.predict import SkinDiseasePipeline
    return SkinDiseasePipeline()


@pytest.fixture
def lesion():
    yy, xx = np.mgrid[:300, :400]
    img = np.full((300, 400, 3), (205, 160, 140), np.uint8)
    img[(yy - 150) ** 2 + (xx - 200) ** 2 < 3000] = (70, 45, 40)
    return Image.fromarray(img)


@needs_models
@pytest.mark.parametrize("clinical, text, used", [
    (None, None, 1), ({"age": 50}, None, 2), (None, "scaly plaque", 2), ({"age": 50, "itch": 1}, "scaly plaque", 3)])
def test_end_to_end_with_any_inputs(pipe, lesion, clinical, text, used):
    r = pipe.predict(lesion, clinical, text)
    assert len(r["branches"]) == used
    assert sum(r["probabilities"].values()) == pytest.approx(1, abs=1e-4)
    assert r["overlay"].size == (224, 224) and 0 <= r["heatmap"].min() and r["heatmap"].max() <= 1
    assert r["recommendation"]["category"] == r["category"]


@needs_models
@pytest.mark.skipif(not C.IMAGE_DIR.exists(), reason="dataset not present")
def test_app_reproduces_the_evaluated_image_vectors(pipe):
    from src import image_model
    from src.data_validation import load_clean
    rows = load_clean().query("fold == -1").sample(12, random_state=0)
    expected = np.load(C.OUTPUTS / "image_feature_vector.npy")[rows.index]
    got = image_model.predict_images(pipe.image_model, image_model.load_images(rows))
    assert np.abs(got - expected).max() < 1e-2


@needs_models
@pytest.mark.parametrize("empty", [None, {}, {"age": None, "gender": None}])
def test_an_empty_form_is_the_same_as_no_form(pipe, lesion, empty):
    r = pipe.predict(lesion, empty)
    assert list(r["branches"]) == ["image"]


@pytest.mark.skipif(not (C.OUTPUTS / "metrics.json").exists(), reason="no results")
def test_a_short_form_does_not_make_the_result_worse():
    import json
    res = json.loads((C.OUTPUTS / "metrics.json").read_text())["profiles"]["leak_free"]
    photo = res["fusion"]["image"][res["fusion"]["image"]["chosen"]]["test"]
    assert res["short_form"]["image+clinical"]["accuracy"] >= photo["accuracy"]


@needs_models
def test_bad_images_are_refused(pipe, tmp_path):
    bad = tmp_path / "x.jpg"
    bad.write_text("not an image")
    with pytest.raises(InvalidInput):
        pipe.predict(bad)
    with pytest.raises(InvalidInput):
        pipe.predict(Image.new("RGB", (300, 300)))


def test_stacked_cache_reads_the_right_photo():
    from src.image_model import Stacked
    a, b = np.random.rand(5, 3, 2), np.random.rand(4, 3, 2)
    joined, stacked = np.concatenate([a, b]), Stacked(a, b)
    assert stacked.shape == joined.shape
    assert all((stacked[i, v] == joined[i, v]).all() for i in range(9) for v in range(3))


def test_pad_answers_fit_the_app_form():
    from src import pad_ufes
    row = {"age": 61, "gender": "FEMALE", "itch": "True", "hurt": "UNK", "bleed": "False",
           "grew": "False", "changed": "True"}
    form = clinical_row(pad_ufes.clinical_form(row)).iloc[0]
    assert (form["gender"], form["itch"], form["bleeding"], form["worsening"],
            form["elderly_patient"]) == ("FEMININO", 1, 0, 1, 1)
    assert np.isnan(form["pain"])
    assert "gender" not in pad_ufes.clinical_form({**row, "gender": float("nan")})


@pytest.mark.skipif(not (C.PAD_DIR / "metadata.csv").exists(), reason="PAD-UFES-20 not present")
def test_pad_patients_are_never_in_both_training_and_test():
    from src import pad_ufes
    df = pad_ufes.load()
    assert not set(df.loc[df["test"], "patient_id"]) & set(df.loc[~df["test"], "patient_id"])
    assert df["label"].notna().all() and df.loc[df["test"], "label"].nunique() == 6
