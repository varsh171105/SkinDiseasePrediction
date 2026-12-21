"""Workflow: Retrieve Recommendation. A rule-based system driven by the predicted category.

The category gives a starting urgency. Safety rules can raise it, never lower it, and each
rule that fires is returned with its reason so the advice can be explained.
"""
import json
from pathlib import Path

from . import config as C

KNOWLEDGE = json.loads((Path(__file__).parent / "recommendations.json").read_text())
PRACTICE_FILE = C.MODELS / "specialist_practice.json"

URGENCY = {0: "Self-monitoring", 1: "Routine appointment", 2: "Appointment within weeks",
           3: "Urgent appointment"}
LOW_CONFIDENCE = 0.50
MELANOMA_ALERT = 0.20
WARNING_SIGNS = {"bleeding": "bleeding", "ulcer": "an ulcer", "worsening": "growth or worsening"}
RISK_FACTORS = {"immunosuppression": "a weakened immune system",
                "personal_history": "a personal history of skin cancer"}

PRACTICE_LABELS = {"referral": "referred for in-person care", "dermatoscopy": "asked for dermoscopy",
                   "procedure": "advised a biopsy or removal", "sunscreen": "advised sun protection",
                   "other_topical": "prescribed a topical treatment"}


def recommend(probabilities, findings=None, cancer_threshold=0.5):
    """probabilities: {class: p}. findings: {column: 0/1} from the clinical form."""
    findings = findings or {}
    category = max(probabilities, key=probabilities.get)
    confidence = probabilities[category]
    entry = KNOWLEDGE[category]
    level, reasons = entry["urgency"], []

    def raise_to(new_level, reason):
        nonlocal level
        if new_level > level:
            level = new_level
            reasons.append(reason)

    if probabilities["Melanoma"] >= MELANOMA_ALERT:
        raise_to(3, f"Melanoma is not ruled out ({probabilities['Melanoma']:.0%} probability).")
    cancer = sum(probabilities[c] for c in C.MALIGNANT)
    if cancer >= cancer_threshold:
        raise_to(2, f"The combined probability of a skin cancer is {cancer:.0%}.")
    signs = [text for key, text in WARNING_SIGNS.items() if findings.get(key)]
    if signs:
        raise_to(2, f"You reported {' and '.join(signs)}.")
    risks = [text for key, text in RISK_FACTORS.items() if findings.get(key)]
    if risks:
        raise_to(2, f"You reported {' and '.join(risks)}.")
    if confidence < LOW_CONFIDENCE:
        raise_to(1, "The model is not confident, so a doctor should look at the lesion.")

    about, guidance = entry["about"], entry["guidance"]
    overridden = level >= 2 and entry["urgency"] < 2
    if overridden:
        # Never print "no treatment needed" next to "see a doctor": the warning replaces it.
        when = "urgently, ideally within two weeks" if level == 3 else "within the next few weeks"
        about = (f"{category} is the closest match, but a skin cancer has not been ruled out. "
                 "Do not rely on this category until a doctor has checked the lesion.")
        guidance = [f"See a dermatologist {when}, even if the lesion looks harmless.",
                    "Do not remove, burn or treat it yourself.",
                    "Take a dated photo with a ruler next to the lesion and bring it to the visit.",
                    "Go sooner if it bleeds, grows or changes colour."]

    return {"category": category, "confidence": confidence, "cancer_probability": cancer,
            "uncertain": confidence < LOW_CONFIDENCE, "urgency_level": level,
            "urgency": URGENCY[level], "escalation_reasons": reasons, "about": about,
            "overridden": overridden, "guidance": guidance, "watch_for": entry["watch_for"],
            "specialist_practice": specialist_practice().get(category, [])}


def build_specialist_practice(dev):
    """What the dataset's teledermatologists actually did for each diagnosis."""
    out = {}
    for name, g in dev.groupby("diagnosis"):
        rate = g[list(PRACTICE_LABELS)].mean().sort_values(ascending=False)
        out[name] = [{"action": PRACTICE_LABELS[k], "share": round(float(v), 3)}
                     for k, v in rate.items() if v >= 0.10]
    PRACTICE_FILE.write_text(json.dumps(out, indent=1))
    return out


def specialist_practice():
    return json.loads(PRACTICE_FILE.read_text()) if PRACTICE_FILE.exists() else {}
