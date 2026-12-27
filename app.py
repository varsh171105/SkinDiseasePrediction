"""Results screen: streamlit run app.py"""
import json

import pandas as pd
import streamlit as st

from src import config as C

st.set_page_config(page_title="Skin Disease Detection", layout="wide")

FINDINGS = {
    "Symptoms": {"itch": "Itching", "pain": "Pain", "bleeding": "Bleeding", "sensitivity": "Altered sensation",
                 "worsening": "Growing or changing", "new_lesion": "New lesion"},
    "Appearance": {"asymmetry": "Asymmetric", "pigmentation": "Dark pigmentation", "erythema": "Redness",
                   "scale": "Scaling", "crust": "Crust", "keratosis": "Rough or horny surface",
                   "ulcer": "Ulcer", "erosion": "Erosion", "pearly": "Pearly border",
                   "infiltration": "Infiltrated", "papule": "Papule (small bump)", "plaque": "Plaque",
                   "patch": "Flat patch", "nodule": "Nodule"},
    "History": {"personal_history": "Personal history of cancer", "family_history": "Family history of cancer",
                "immunosuppression": "Weakened immune system", "comorbidities": "Other illnesses",
                "ongoing_treatment": "Already being treated"},
}
GENDER = {"Not given": None, "Female": "FEMININO", "Male": "MASCULINO"}
DURATION = {"Not given": None, "Less than 1 week": "less than 1 week", "1 to 4 weeks": "1 to 4 weeks",
            "1 to 3 months": "1 to 3 months", "3 to 6 months": "3 to 6 months",
            "More than 6 months": "more than 6 months"}
BRANCH = {"image": "Image (EfficientNet-B0)", "clinical": "Clinical data (Random Forest)",
          "text": "Clinical text (TF-IDF)"}


@st.cache_resource(show_spinner="Loading models")
def pipeline():
    from src.predict import SkinDiseasePipeline      # TensorFlow is slow to import
    return SkinDiseasePipeline()


def percent_table(rows, first):
    rows = [{**r, "Probability": round(100 * r["Probability"])} for r in rows]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
        first: st.column_config.TextColumn(width="medium"),
        "Probability": st.column_config.ProgressColumn(format="%d%%", min_value=0, max_value=100)})


def show(result):
    rec = result["recommendation"]
    st.divider()
    left, right = st.columns([5, 6], gap="large")
    with left:
        st.subheader("Where the model looked")
        a, b = st.columns(2)
        a.image(result["photo"], caption="Your photo", width="stretch")
        b.image(result["overlay"], caption=f"Grad-CAM for {result['category']}", width="stretch")
        if result["heatmap"].max() > 0:
            st.caption("Red areas pushed the image model most towards this category. "
                       "If they fall outside the lesion, do not trust the result.")
        else:
            st.caption("Nothing in the photo pointed to this category. "
                       "It comes from the clinical data and text.")
    with right:
        st.subheader(("Closest match: " if rec["overridden"] else "") + result["category"])
        c1, c2, c3 = st.columns(3)
        c1.metric("Confidence", f"{result['confidence']:.0%}")
        c2.metric("Any skin cancer", f"{rec['cancer_probability']:.0%}")
        c3.metric("Inputs used", f"{len(result['branches'])} of 3")
        message = f"**{rec['urgency']}.** " + " ".join(rec["escalation_reasons"])
        [st.success, st.info, st.warning, st.error][rec["urgency_level"]](message)
        st.write(rec["about"])
        percent_table([{"Category": k, "Probability": v} for k, v in
                       sorted(result["probabilities"].items(), key=lambda kv: -kv[1])], "Category")

    st.subheader("Recommendation")
    a, b, c = st.columns(3, gap="large")
    a.markdown("**What to do**\n" + "\n".join(f"- {x}" for x in rec["guidance"]))
    b.markdown("**See a doctor sooner if you notice**\n" + "\n".join(f"- {x}" for x in rec["watch_for"]))
    if rec["specialist_practice"] and not rec["overridden"]:
        c.markdown(f"**What specialists did for {result['category']} in the dataset**\n" + "\n".join(
            f"- {x['share']:.0%} {x['action']}" for x in rec["specialist_practice"]))

    with st.expander("What each input predicted on its own"):
        rows = []
        for m, probs in result["branches"].items():
            top = max(probs, key=probs.get)
            rows.append({"Input": BRANCH[m], "Top category": top, "Probability": probs[top]})
        percent_table(rows, "Input")


st.title("Skin disease detection")
st.write("Add a close-up photo of one skin lesion. Clinical details and notes are optional, and the more you "
         "add, the more accurate it is. Leave out anything you do not know.")
st.caption("Student research project. It covers six conditions only and is not a diagnosis. "
           "Any lesion that worries you should be seen by a doctor.")

photo_col, form_col = st.columns([4, 7], gap="large")
with photo_col:
    source = st.segmented_control("Photo", ["Upload", "Camera"], default="Upload")
    if source == "Camera":
        photo = st.camera_input("Fill the frame with the lesion")
    else:
        photo = st.file_uploader("JPG or PNG", type=["jpg", "jpeg", "png"])
        if photo:
            st.image(photo, width=260)

with form_col:
    a, b, c = st.columns(3)
    age = a.number_input("Age", 1, 120, value=None, placeholder="Not given")
    gender = b.selectbox("Gender", GENDER)
    duration = c.selectbox("Present for", DURATION)
    findings = {}
    for group, options in FINDINGS.items():
        chosen = st.pills(group, list(options), selection_mode="multi", format_func=options.get,
                          wrap=True) or []
        if st.checkbox("I checked all of these. The ones not selected are a definite no.", key=f"all_{group}"):
            findings.update(dict.fromkeys(options, 0))
        findings.update(dict.fromkeys(chosen, 1))
    text = st.text_area("Clinical history and description of the lesion, in English", height=90,
                        placeholder="e.g. dark lesion on back growing for 6 months, irregular border, no bleeding")

if st.button("Analyse", type="primary", disabled=photo is None):
    # Findings that are neither selected nor ruled out are left out, which means "not known".
    clinical = {"age": age, "gender": GENDER[gender], "lesion_evolution": DURATION[duration], **findings}
    model = pipeline()
    from src.predict import InvalidInput
    try:
        with st.spinner("Analysing"):
            st.session_state["result"] = model.predict(photo, clinical, text)
    except InvalidInput as err:
        st.session_state.pop("result", None)
        st.error(str(err))

if photo is None:
    st.session_state.pop("result", None)
if "result" in st.session_state:
    show(st.session_state["result"])

metrics_file = C.OUTPUTS / "metrics.json"
if metrics_file.exists():
    with st.expander("How accurate is this?"):
        r = json.loads(metrics_file.read_text())
        res = r["profiles"]["leak_free"]
        f = res["fusion"]["image+clinical+text"]
        t, alert = f[f["chosen"]]["test"], res["cancer_alert"]
        st.write(f"On {r['n_test']} test cases the model never saw, using all three inputs: "
                 f"{t['accuracy']:.0%} accuracy and {t['macro_f1']:.2f} macro F1 across six categories. "
                 f"The skin cancer alert caught {alert['cancers'] - alert['missed']} of {alert['cancers']} cancers.")
        external = C.OUTPUTS / "external_test.json"
        if external.exists():
            pad = json.loads(external.read_text())["combined"]["pad_held_out"]
            st.write(f"On {pad['photos']} photos of {pad['patients']} other patients from a second dataset "
                     f"(PAD-UFES-20), the photo alone was right {pad['image']['accuracy']:.0%} of the time.")
        st.image(str(C.ROOT / "docs" / "figures" / "confusion_matrix.png"), width=520)
