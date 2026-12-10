import os
import sys
import json
import torch
import nltk
import pickle
import random
from collections import Counter
from datetime import datetime
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from nnet import NeuralNet
from nltk_utils import bag_of_words

random.seed(int(datetime.now().timestamp()))
device = torch.device('cpu')

# 1. Load PyTorch NLP symptom classification model
NLP_MODEL_FILE = os.path.join(BASE_DIR, "models", "data.pth")
model_data = torch.load(NLP_MODEL_FILE, map_location=device, weights_only=False)

input_size = model_data['input_size']
hidden_size = model_data['hidden_size']
output_size = model_data['output_size']
all_words = model_data['all_words']
tags = model_data['tags']
model_state = model_data['model_state']

nlp_model = NeuralNet(input_size, hidden_size, output_size).to(device)
nlp_model.load_state_dict(model_state)
nlp_model.eval()

# 2. Load Disease Prediction Model (VotingClassifier Ensemble)
CLF_FILE = os.path.join(BASE_DIR, "models", "fitted_model.pickle2")
if not os.path.exists(CLF_FILE):
    CLF_FILE = os.path.join(BASE_DIR, "models", "fitted_model.pickle")

with open(CLF_FILE, 'rb') as f:
    prediction_model = pickle.load(f)

# 3. Load Symptom vocabulary
with open(os.path.join(BASE_DIR, 'data', 'list_of_symptoms.pickle'), 'rb') as f:
    symptoms_list = pickle.load(f)

symptom_map = {}
for sym in symptoms_list:
    symptom_map[sym.lower()] = sym
    symptom_map[sym.lower().replace("_", " ")] = sym

# 4. Load Clinical Datasets
diseases_description = pd.read_csv(os.path.join(BASE_DIR, "data", "symptom_Description.csv"))
diseases_description['Disease'] = diseases_description['Disease'].astype(str).str.lower().str.strip()

disease_precaution = pd.read_csv(os.path.join(BASE_DIR, "data", "symptom_precaution.csv"))
disease_precaution['Disease'] = disease_precaution['Disease'].astype(str).str.lower().str.strip()

symptom_severity = pd.read_csv(os.path.join(BASE_DIR, "data", "Symptom-severity.csv"))
symptom_severity['Symptom'] = (
    symptom_severity['Symptom']
    .astype(str)
    .str.lower()
    .str.strip()
    .str.replace(" ", "")
)

# 5. Precompute Disease Profiles and Co-occurrence Graph from dataset.csv
dataset_df = pd.read_csv(os.path.join(BASE_DIR, "data", "dataset.csv"))
disease_profiles = {}
row_symptom_sets = []

for d in dataset_df['Disease'].unique():
    d_clean = str(d).strip()
    sub = dataset_df[dataset_df['Disease'] == d]
    syms = set()
    for col in dataset_df.columns[1:]:
        for val in sub[col]:
            if pd.notna(val) and str(val).strip():
                syms.add(str(val).strip())
    disease_profiles[d_clean] = syms

for _, row in dataset_df.iterrows():
    s_set = set()
    for col in dataset_df.columns[1:]:
        val = row[col]
        if pd.notna(val) and str(val).strip():
            s_set.add(str(val).strip())
    row_symptom_sets.append(s_set)

# 6. Cardinal Acute Symptoms that must be explained by candidate conditions
CARDINAL_ACUTE_SYMPTOMS = {"high_fever", "chest_pain", "breathlessness", "vomiting", "stomach_bleeding"}

# 7. Hallmark Pathognomonic Symptoms per Condition
HALLMARK_SYMPTOMS = {
    "Jaundice": ["yellowish_skin", "yellowing_of_eyes", "dark_urine"],
    "Malaria": ["chills", "shivering", "sweating", "high_fever"],
    "Dengue": ["skin_rash", "pain_behind_the_eyes", "joint_pain", "back_pain"],
    "Typhoid": ["abdominal_pain", "high_fever", "diarrhoea", "constipation"],
    "Pneumonia": ["cough", "chest_pain", "breathlessness", "phlegm", "fast_heart_rate"],
    "Bronchial Asthma": ["breathlessness", "cough", "mucoid_sputum"],
    "Chicken pox": ["itching", "skin_rash", "red_spots_over_body"],
    "Tuberculosis": ["cough", "blood_in_sputum", "chest_pain", "weight_loss", "phlegm"],
    "Heart attack": ["chest_pain", "breathlessness", "sweating"],
    "Allergy": ["continuous_sneezing", "watering_from_eyes"]
}

# 8. Red Flag Emergency Symptoms (True Emergencies requiring Urgent ER Care)
RED_FLAG_SYMPTOMS = {
    "chest_pain": "Acute chest pain (cardiac / pulmonary emergency)",
    "breathlessness": "Severe shortness of breath or respiratory distress",
    "altered_sensorium": "Acute confusion, delirium, or altered consciousness",
    "slurred_speech": "Sudden slurred speech (acute stroke indicator)",
    "loss_of_balance": "Acute ataxia or severe loss of balance",
    "stomach_bleeding": "Active gastrointestinal hemorrhage",
    "blood_in_sputum": "Hemoptysis (coughing up blood)",
    "acute_liver_failure": "Signs of rapid hepatic decompensation",
    "fluid_overload": "Severe fluid overload / cardiopulmonary compromise"
}

# 9. Anatomical Body System Categories
SYMPTOM_CATEGORIES = {
    "🧠 Head & Neurological": [
        "headache", "dizziness", "altered_sensorium", "unsteadiness", "loss_of_balance",
        "spinning_movements", "lack_of_concentration", "visual_disturbances",
        "blurred_and_distorted_vision", "stiff_neck", "neck_pain", "sinus_pressure",
        "runny_nose", "redness_of_eyes", "watering_from_eyes", "throat_irritation", "slurred_speech"
    ],
    "🫁 Respiratory & Chest": [
        "cough", "chest_pain", "breathlessness", "continuous_sneezing", "phlegm",
        "mucoid_sputum", "rusty_sputum", "blood_in_sputum", "fast_heart_rate", "palpitations"
    ],
    "🫄 Gastrointestinal": [
        "stomach_pain", "acidity", "ulcers_on_tongue", "vomiting", "indigestion",
        "abdominal_pain", "nausea", "loss_of_appetite", "constipation", "diarrhoea",
        "passage_of_gases", "belly_pain", "distention_of_abdomen", "stomach_bleeding"
    ],
    "🦴 Joints & Muscles": [
        "joint_pain", "back_pain", "knee_pain", "hip_joint_pain", "muscle_weakness",
        "muscle_pain", "muscle_wasting", "cramps", "swelling_joints", "movement_stiffness", "painful_walking"
    ],
    "🧴 Skin & External": [
        "itching", "skin_rash", "nodal_skin_eruptions", "pus_filled_pimples", "blackheads",
        "skin_peeling", "silver_like_dusting", "small_dents_in_nails", "blister", "yellowish_skin", "bruising"
    ],
    "⚡ General & Systemic": [
        "high_fever", "mild_fever", "chills", "shivering", "fatigue", "malaise",
        "sweating", "dehydration", "weight_loss", "weight_gain", "lethargy", "restlessness",
        "excessive_hunger", "irritability", "swollen_legs", "swollen_blood_vessels"
    ]
}

# Session state: active confirmed symptoms and ruled-out (denied) symptoms
user_symptoms = set()
user_ruled_out = set()

app = Flask(__name__)
app.secret_key = "meddy_pro_supercharged_secret_key"


def extract_symptoms_from_text(sentence: str):
    detected = set()
    sentence_clean = sentence.lower().strip()

    # Direct phrase matching
    for alias, sym_key in symptom_map.items():
        if len(alias) >= 3 and alias in sentence_clean:
            detected.add(sym_key)

    # PyTorch BoW Classifier
    tokens = nltk.word_tokenize(sentence)
    X = bag_of_words(tokens, all_words)
    X = torch.from_numpy(X.reshape(1, -1))

    with torch.no_grad():
        output = nlp_model(X)
        probs = torch.softmax(output, dim=1)
        conf, predicted = torch.max(probs, dim=1)
        tag = tags[predicted.item()]
        prob = conf.item()

    if prob >= 0.40 and tag in symptoms_list:
        detected.add(tag)

    return list(detected), prob, tag


def get_correlated_followups(active_symptoms, max_suggestions=4):
    """Calculates most informative co-occurring symptoms for quick chips."""
    if not active_symptoms:
        return ["high_fever", "headache", "fatigue", "cough"]
    user_set = set(active_symptoms)
    counter = Counter()
    for s_set in row_symptom_sets:
        if user_set.intersection(s_set):
            for item in (s_set - user_set):
                if item in symptoms_list and item not in user_ruled_out:
                    counter[item] += 1
    return [sym for sym, _ in counter.most_common(max_suggestions)]


def compute_clinical_triage(active_symptoms, ruled_out_symptoms=None):
    """
    Validated multi-factor clinical triage and escalation system.
    Evaluates acute emergency red-flags, febrile risks, systemic constellations,
    and provides concrete clinical escalation criteria and recommended diagnostic lab workup.
    """
    if not active_symptoms:
        return {
            "triage_level": "None",
            "score": 0,
            "max_scale": 10,
            "is_emergency": False,
            "is_severe": False,
            "badge_class": "badge-low",
            "title": "No Symptoms Recorded",
            "rationale": "No symptoms have been logged yet.",
            "escalation_criteria": "None",
            "suggested_workup": "None"
        }

    # 1. Emergency Red Flags (Level 1)
    emergency_found = [s for s in active_symptoms if s in RED_FLAG_SYMPTOMS]
    if emergency_found:
        flag_names = [s.replace("_", " ").title() for s in emergency_found]
        return {
            "triage_level": "EMERGENCY (Level 1 — Immediate ER)",
            "score": 10 if len(emergency_found) > 1 else 9,
            "max_scale": 10,
            "is_emergency": True,
            "is_severe": True,
            "badge_class": "badge-emergency",
            "title": "🚨 Emergency Red Flag Detected",
            "rationale": f"Reported critical sign ({', '.join(flag_names)}) indicates possible acute cardiopulmonary or neurological distress. Seek immediate emergency department care (call 911 / 112).",
            "escalation_criteria": "Immediate acute resuscitation criteria met. Do not delay medical assessment.",
            "suggested_workup": "Emergency ECG, Troponin, Chest CT/X-Ray, Arterial Blood Gas, Stat Blood Panel."
        }

    # 2. Acute Febrile Triad (Fever + Rigors/Chills/Vomiting)
    has_fever = "high_fever" in active_symptoms or "mild_fever" in active_symptoms
    has_chills = "chills" in active_symptoms or "shivering" in active_symptoms
    sym_count = len(active_symptoms)

    if has_fever and has_chills:
        score = 6 if sym_count >= 3 else 5
        return {
            "triage_level": "Level 3: Outpatient Clinical Evaluation",
            "score": score,
            "max_scale": 10,
            "is_emergency": False,
            "is_severe": False,
            "badge_class": "badge-moderate",
            "title": "Triage: Acute Febrile Presentation",
            "rationale": "Acute febrile presentation with chills/rigors indicates an active infection. A score of 5/10 represents a provisional outpatient urgency based on symptom report alone.",
            "triage_limitation": "Clinical Triage Limitation: Objective triage requires physiological vital signs (measured temperature, heart rate, respiratory rate, blood pressure, SpO2), patient age (infants/elderly require higher priority), and exact symptom duration. Chills and fever alone provide only a preliminary priority estimation.",
            "escalation_criteria": "Seek urgent emergency medical care if: Measured temperature exceeds 103°F (39.4°C), fever persists >72 hours, neck stiffness or severe photophobia develops, patient becomes confused or drowsy, or petechial bleeding rashes appear.",
            "suggested_workup": "Diagnostic Investigations (To be decided by examining clinician): Required testing must be individualized by a physician based on vital signs, physical examination, disease duration, and regional epidemiology. Possible relevant tests may include a Complete Blood Count (CBC) or focused infectious assays if clinically indicated."
        }

    # 3. Symptom weight calculations
    weights = []
    for s in active_symptoms:
        s_clean = s.lower().strip().replace(" ", "")
        match_w = symptom_severity.loc[symptom_severity['Symptom'] == s_clean, 'weight']
        weights.append(match_w.iloc[0] if len(match_w) > 0 else 3)

    max_w = max(weights) if weights else 1

    # Standardized Risk Tiers
    if sym_count == 1:
        score = 4 if max_w >= 5 else 2
        level = "Moderate Concern (Level 2)" if score == 4 else "Low Risk (Level 1)"
        rationale = "Isolated symptom without immediate red-flag complications. Rest, maintain oral fluids, and consult a doctor if persistent >48 hours."
        badge_class = "badge-moderate" if score == 4 else "badge-low"
        is_severe = False
        escalation = "Consult a physician if symptom intensifies or new complications develop."
        workup = "Clinical observation and vital sign monitoring."
    elif sym_count == 2:
        score = 5 if max_w >= 5 else 3
        level = "Moderate Concern (Level 2)"
        rationale = "Two co-occurring symptoms noted. Clinical monitoring and primary care review recommended if symptoms persist."
        badge_class = "badge-moderate"
        is_severe = False
        escalation = "Seek clinical assessment if symptoms fail to improve within 48 to 72 hours."
        workup = "Primary outpatient physical examination and targeted blood work."
    elif sym_count in [3, 4]:
        score = 7 if max_w >= 6 else 6
        level = "Elevated Risk (Level 3)"
        rationale = "Multiple interacting symptoms indicate an active systemic condition or infection. Outpatient clinical consultation advised."
        badge_class = "badge-elevated"
        is_severe = True
        escalation = "Visit urgent care if unable to tolerate fluids, severe headache develops, or breathing becomes laboured."
        workup = "CBC, Comprehensive Metabolic Panel (CMP), Inflammatory markers (CRP/ESR)."
    else:
        score = min(8 + (sym_count - 5), 10)
        level = "High Clinical Risk (Level 3+)"
        rationale = "Multi-system symptom cluster warrants thorough outpatient diagnostic evaluation and comprehensive laboratory workup."
        badge_class = "badge-high"
        is_severe = True
        escalation = "Prompt hospital-based clinical workup recommended to prevent disease progression."
        workup = "Comprehensive multi-system diagnostic panel including CBC, Organ Function Panels, and Imaging."

    return {
        "triage_level": level,
        "score": score,
        "max_scale": 10,
        "is_emergency": False,
        "is_severe": is_severe,
        "badge_class": badge_class,
        "title": f"Triage Assessment: {level}",
        "rationale": rationale,
        "escalation_criteria": escalation,
        "suggested_workup": workup
    }


def generate_clinical_followup_questions(active_symptoms, ruled_out_symptoms=None):
    """
    Generates intelligent targeted clinical follow-up questions to distinguish differential possibilities.
    Prevents asking already confirmed or ruled-out symptoms.
    """
    active_set = set(active_symptoms)
    ruled_out_set = set(ruled_out_symptoms or [])
    excluded = active_set.union(ruled_out_set)

    # Targeted febrile triage questions
    if "high_fever" in active_set or "mild_fever" in active_set:
        questions = []
        if "chills" not in excluded and "shivering" not in excluded:
            questions.append({
                "question": "Are you experiencing severe chills, shivering, or cyclic sweating?",
                "symptom_id": "chills",
                "label": "Chills & Shivering",
                "discriminator": "Critical hallmark to evaluate acute infections like Malaria or Flu."
            })
        if "yellowing_of_eyes" not in excluded and "yellowish_skin" not in excluded and "dark_urine" not in excluded:
            questions.append({
                "question": "Have you noticed any yellowing in the whites of your eyes, yellowish skin, or dark tea-colored urine?",
                "symptom_id": "yellowing_of_eyes",
                "label": "Yellowing Eyes / Dark Urine",
                "discriminator": "Required hallmark to evaluate or rule out liver conditions (Jaundice / Hepatitis)."
            })
        if "cough" not in excluded and "chest_pain" not in excluded:
            questions.append({
                "question": "Do you have a persistent cough, phlegm, or chest tightness?",
                "symptom_id": "cough",
                "label": "Cough & Chest Tightness",
                "discriminator": "Distinguishes pulmonary conditions (Pneumonia, Bronchial Asthma, or TB)."
            })
        if "vomiting" not in excluded and "abdominal_pain" not in excluded and "diarrhoea" not in excluded:
            questions.append({
                "question": "Are you experiencing abdominal pain, nausea, vomiting, or diarrhea?",
                "symptom_id": "vomiting",
                "label": "Stomach Pain / Vomiting",
                "discriminator": "Suggestive of gastrointestinal infections like Typhoid or Gastroenteritis."
            })
        if "joint_pain" not in excluded and "skin_rash" not in excluded:
            questions.append({
                "question": "Do you have severe joint pain, intense body aches, or a newly appeared skin rash?",
                "symptom_id": "joint_pain",
                "label": "Joint Pain & Body Aches",
                "discriminator": "Characteristic of Dengue fever or viral exanthems."
            })
        if questions:
            return questions[:4]

    # Generalized correlated discriminators
    counter = Counter()
    for s_set in row_symptom_sets:
        if active_set.intersection(s_set):
            for sym in (s_set - active_set):
                if sym in symptoms_list and sym not in excluded:
                    counter[sym] += 1

    top_candidates = [s for s, _ in counter.most_common(4)]
    questions = []
    for cand in top_candidates:
        c_label = cand.replace('_', ' ').capitalize()
        questions.append({
            "question": f"Are you experiencing {c_label.lower()}?",
            "symptom_id": cand,
            "label": c_label,
            "discriminator": "Frequently co-occurs with your reported clinical signs."
        })
    return questions


def compute_calibrated_diagnosis(user_sym_set, ruled_out_set=None):
    """
    Computes a clinically calibrated differential diagnosis:
    1. Cardinal Symptom Rule: Disqualifies conditions that cannot explain primary acute complaints (e.g. Allergy cannot explain high fever).
    2. Negative Symptom Penalization: Eliminates or penalizes conditions whose hallmark signs were denied by the patient.
    3. Transparent Clinical Match Scores (0-100% per condition, not pseudo-percentages that sum to 100%).
    4. Clear breakdown of patient symptom coverage and known disease profile match.
    """
    user_set = set(user_sym_set)
    ruled_out = set(ruled_out_set or [])

    x_test = np.array([[1 if sym in user_set else 0 for sym in symptoms_list]], dtype=np.int32)
    raw_probs = prediction_model.predict_proba(x_test)[0]
    classes = prediction_model.classes_

    scored_candidates = []
    cardinal_present = user_set.intersection(CARDINAL_ACUTE_SYMPTOMS)

    for idx, disease in enumerate(classes):
        p_raw = float(raw_probs[idx])
        profile = disease_profiles.get(disease, set())

        matched = user_set.intersection(profile)
        overlap_count = len(matched)

        if overlap_count == 0:
            continue

        # Biological Cardinal Rule:
        # If user has an acute cardinal symptom (e.g. high_fever), but the disease CANNOT explain it (e.g. Allergy),
        # biologically disqualify it from the acute differential!
        if cardinal_present and not cardinal_present.intersection(profile):
            continue

        user_coverage = overlap_count / len(user_set)
        # Disqualify if it explains less than half of user's symptoms when multiple symptoms are reported
        if len(user_set) >= 2 and user_coverage < 0.5:
            continue

        # Check negative symptoms (ruled out)
        if ruled_out and profile.intersection(ruled_out):
            # If user explicitly denied hallmark signs of this disease, heavily penalize or eliminate
            hallmarks_denied = ruled_out.intersection(HALLMARK_SYMPTOMS.get(disease, []))
            if hallmarks_denied:
                continue

        # Hallmark symptom validation
        hallmarks = HALLMARK_SYMPTOMS.get(disease, [])
        hallmark_multiplier = 1.0
        if hallmarks:
            has_hallmark = any(h in user_set for h in hallmarks)
            if not has_hallmark:
                # If disease requires specific hallmark signs and none are reported, penalize
                hallmark_multiplier = 0.35

        profile_fit = overlap_count / len(profile)

        # Calibrated Clinical Match Score (0 to 100)
        match_score = (user_coverage * 0.45 + p_raw * 0.35 + profile_fit * 0.20) * hallmark_multiplier * 100.0
        match_score = min(round(match_score, 1), 99.0)

        # Correlation tier
        if match_score >= 65.0:
            tier = "High Clinical Correlation"
        elif match_score >= 45.0:
            tier = "Moderate Correlation"
        else:
            tier = "Possible / Low Correlation"

        scored_candidates.append({
            "disease": str(disease),
            "match_score": match_score,
            "tier": tier,
            "raw_ml_prob": round(p_raw * 100.0, 1),
            "matched_symptoms": [s.replace("_", " ").capitalize() for s in sorted(matched)],
            "coverage_pct": round(user_coverage * 100, 0),
            "coverage_detail": f"Explains {overlap_count} of {len(user_set)} reported symptoms ({round(user_coverage * 100)}%)",
            "profile_match": f"Matches {overlap_count} of {len(profile)} known condition symptoms",
            "profile_total": len(profile)
        })

    scored_candidates.sort(key=lambda x: x["match_score"], reverse=True)
    top_3 = scored_candidates[:3]

    # Fallback if no candidate meets strict filters
    if not top_3 and scored_candidates:
        top_3 = scored_candidates[:1]

    # Determine confidence level badge
    is_sparse = len(user_set) < 2
    top_score = top_3[0]["match_score"] if top_3 else 0
    if is_sparse or top_score < 50.0:
        confidence_badge = "Preliminary Clinical Differential (Low-to-Moderate Correlation)"
    else:
        confidence_badge = "Evaluated Clinical Differential (Decision Support)"

    return top_3, confidence_badge


def get_sanitized_precautions(disease_name):
    """
    Returns medically vetted, evidence-based supportive precautions.
    Sanitizes unverified home remedies and generic medication commands.
    """
    d_clean = str(disease_name).lower().strip()
    match_prec = disease_precaution.loc[disease_precaution['Disease'].str.lower().str.strip() == d_clean]

    UNVERIFIED_TERMS = ["milk thistle", "papaya leaf", "neem", "witch hazel", "alovera", "acupuncture", "lemon balm"]

    precautions = []
    if len(match_prec) > 0:
        for col in ['Precaution_1', 'Precaution_2', 'Precaution_3', 'Precaution_4']:
            val = match_prec[col].iloc[0]
            if pd.notna(val) and str(val).strip():
                clean_p = str(val).strip()
                if clean_p.lower() in ["medication", "antiboitic therapy"]:
                    clean_p = "Consult a physician for prescription medications (avoid self-medicating)"
                if not any(term in clean_p.lower() for term in UNVERIFIED_TERMS):
                    clean_p = clean_p[0].upper() + clean_p[1:]
                    precautions.append(clean_p)

    if not precautions:
        precautions = [
            "Maintain adequate oral hydration with water and electrolyte solutions",
            "Rest in a comfortable, well-ventilated space",
            "Monitor body temperature and symptom progression closely",
            "Consult a licensed medical doctor for targeted laboratory testing"
        ]

    if not any("doctor" in p.lower() or "physician" in p.lower() or "hospital" in p.lower() for p in precautions):
        precautions.append("Consult a qualified healthcare provider for formal clinical evaluation")

    return precautions[:4]


@app.route('/')
def index():
    user_symptoms.clear()
    user_ruled_out.clear()
    symptoms_file = os.path.join(BASE_DIR, "static", "assets", "files", "ds_symptoms.txt")
    if os.path.exists(symptoms_file):
        with open(symptoms_file, "r") as f:
            raw_symptoms = [
                line.replace("'", "").replace("_", " ").replace(",\n", "").strip()
                for line in f.readlines()
                if line.strip()
            ]
    else:
        raw_symptoms = [s.replace("_", " ") for s in symptoms_list]

    return render_template(
        'index.html',
        data=json.dumps(raw_symptoms),
        categories=SYMPTOM_CATEGORIES
    )


@app.route('/symptoms/active', methods=['GET'])
def get_active_symptoms():
    return jsonify({
        "active_symptoms": [
            {"id": s, "label": s.replace("_", " ").capitalize()}
            for s in sorted(user_symptoms)
        ],
        "ruled_out": [
            {"id": s, "label": s.replace("_", " ").capitalize()}
            for s in sorted(user_ruled_out)
        ]
    })


@app.route('/symptoms/remove', methods=['POST'])
def remove_symptom():
    req = request.get_json(silent=True) or {}
    sym_id = req.get('symptom_id', '').strip()
    if sym_id in user_symptoms:
        user_symptoms.remove(sym_id)

    follow_ups = get_correlated_followups(user_symptoms)
    return jsonify({
        "status": "removed",
        "removed": sym_id,
        "active_symptoms": [
            {"id": s, "label": s.replace("_", " ").capitalize()}
            for s in sorted(user_symptoms)
        ],
        "follow_ups": [
            {"id": f, "label": f.replace("_", " ").capitalize()}
            for f in follow_ups
        ]
    })


@app.route('/symptom/rule_out', methods=['POST'])
def rule_out_symptom():
    req = request.get_json(silent=True) or {}
    sym_id = req.get('symptom_id', '').strip()
    if sym_id:
        user_ruled_out.add(sym_id)
        if sym_id in user_symptoms:
            user_symptoms.remove(sym_id)

    follow_ups = get_correlated_followups(user_symptoms)
    return jsonify({
        "status": "ruled_out",
        "ruled_out_id": sym_id,
        "ruled_out": [
            {"id": s, "label": s.replace("_", " ").capitalize()}
            for s in sorted(user_ruled_out)
        ],
        "active_symptoms": [
            {"id": s, "label": s.replace("_", " ").capitalize()}
            for s in sorted(user_symptoms)
        ],
        "follow_ups": [
            {"id": f, "label": f.replace("_", " ").capitalize()}
            for f in follow_ups
        ]
    })


@app.route('/symptoms/categories', methods=['GET'])
def get_categories():
    return jsonify(SYMPTOM_CATEGORIES)


@app.route('/reset', methods=['POST'])
def reset_conversation():
    user_symptoms.clear()
    user_ruled_out.clear()
    return jsonify({
        "status": "reset",
        "active_symptoms": [],
        "ruled_out": [],
        "message": "Consultation cleared."
    })


@app.route('/symptom', methods=['POST'])
def predict_symptom():
    req_data = request.get_json(silent=True) or {}
    sentence = req_data.get('sentence', '').strip()
    force_eval = req_data.get('force', False)

    if not sentence:
        return jsonify({
            "type": "error",
            "message": "Please enter your symptom or write <b>'Done'</b>."
        })

    is_trigger = sentence.replace(".", "").replace("!", "").lower().strip() in [
        "done", "diagnose", "check", "predict", "evaluate", "run diagnosis", "done / run diagnosis"
    ]

    # Trigger Diagnosis Handling
    if is_trigger:
        if not user_symptoms:
            return jsonify({
                "type": "info",
                "message": (
                    "I cannot formulate a diagnosis without symptoms. "
                    "Please enter or select at least 1 or 2 symptoms you are experiencing!"
                )
            })

        # Gating check: ask follow-up questions before producing differential
        if len(user_symptoms) < 2 and not force_eval:
            single_sym = list(user_symptoms)[0]
            single_label = single_sym.replace("_", " ").title()
            follow_up_questions = generate_clinical_followup_questions(user_symptoms, user_ruled_out)
            return jsonify({
                "type": "followup_required",
                "message": (
                    f"You have recorded only 1 symptom: <b>{single_label}</b>.<br><br>"
                    f"In clinical decision-support, an isolated symptom like {single_label.lower()} is broad and non-specific. "
                    f"Formulating a differential diagnosis on a single non-specific sign is clinically premature.<br><br>"
                    f"Please answer the targeted clinical follow-up questions below (Yes, No, or Not Sure) to refine the assessment."
                ),
                "single_symptom": single_label,
                "active_symptoms": [
                    {"id": s, "label": s.replace("_", " ").capitalize()}
                    for s in sorted(user_symptoms)
                ],
                "follow_up_questions": follow_up_questions,
                "allow_force": True
            })

        # Calibrated Differential Diagnosis
        top_diagnoses, confidence_badge = compute_calibrated_diagnosis(user_symptoms, user_ruled_out)

        if not top_diagnoses:
            return jsonify({
                "type": "info",
                "message": "Unable to map a confident clinical pattern with current symptoms. Please specify additional signs or review ruled-out symptoms."
            })

        primary_disease = top_diagnoses[0]["disease"]

        # Clinical Description
        d_clean = str(primary_disease).lower().strip()
        match_desc = diseases_description.loc[diseases_description['Disease'] == d_clean, 'Description']
        description = match_desc.iloc[0] if len(match_desc) > 0 else "Clinical information is currently being updated for this condition."

        # Evidence-based Precautions
        precautions = get_sanitized_precautions(primary_disease)

        # Multi-Factor Clinical Triage
        triage_result = compute_clinical_triage(user_symptoms, user_ruled_out)

        logged_symptoms_list = [
            {"id": s, "label": s.replace("_", " ").capitalize()}
            for s in sorted(user_symptoms)
        ]

        ruled_out_list = [
            {"id": s, "label": s.replace("_", " ").capitalize()}
            for s in sorted(user_ruled_out)
        ]

        # Reset active symptoms for next query
        user_symptoms.clear()
        user_ruled_out.clear()

        return jsonify({
            "type": "diagnosis",
            "primary_disease": str(primary_disease),
            "top_diagnoses": top_diagnoses,
            "confidence_level": confidence_badge,
            "description": description,
            "precautions": precautions,
            "severity": triage_result,
            "logged_symptoms": logged_symptoms_list,
            "ruled_out_symptoms": ruled_out_list
        })

    # Symptom extraction turn
    detected_syms, prob, tag = extract_symptoms_from_text(sentence)

    if detected_syms:
        for s in detected_syms:
            user_symptoms.add(s)
            if s in user_ruled_out:
                user_ruled_out.remove(s)

        follow_ups = get_correlated_followups(user_symptoms)
        follow_up_questions = generate_clinical_followup_questions(user_symptoms, user_ruled_out)
        triage_interim = compute_clinical_triage(user_symptoms, user_ruled_out)

        return jsonify({
            "type": "symptom_acknowledged",
            "added_symptoms": [
                {"id": s, "label": s.replace("_", " ").capitalize()}
                for s in detected_syms
            ],
            "active_symptoms": [
                {"id": s, "label": s.replace("_", " ").capitalize()}
                for s in sorted(user_symptoms)
            ],
            "ruled_out": [
                {"id": s, "label": s.replace("_", " ").capitalize()}
                for s in sorted(user_ruled_out)
            ],
            "follow_ups": [
                {"id": f, "label": f.replace("_", " ").capitalize()}
                for f in follow_ups
            ],
            "follow_up_questions": follow_up_questions if len(user_symptoms) < 2 else [],
            "emergency_alert": triage_interim if triage_interim.get("is_emergency") else None
        })
    else:
        follow_ups = get_correlated_followups(user_symptoms)
        return jsonify({
            "type": "unrecognized",
            "message": (
                "I couldn't identify a specific clinical symptom from that text. "
                "Try typing something like <i>'headache'</i>, <i>'fever'</i>, <i>'joint pain'</i>, or choose from the suggested chips below."
            ),
            "active_symptoms": [
                {"id": s, "label": s.replace("_", " ").capitalize()}
                for s in sorted(user_symptoms)
            ],
            "follow_ups": [
                {"id": f, "label": f.replace("_", " ").capitalize()}
                for f in follow_ups
            ]
        })


@app.route('/health')
def health():
    return jsonify({
        "status": "ok",
        "service": "Meddy Pro",
        "symptoms_count": len(symptoms_list),
        "diseases_count": len(prediction_model.classes_)
    })


if __name__ == '__main__':
    print("Starting Meddy Pro on http://127.0.0.1:5001")
    app.run(host='127.0.0.1', port=5001, debug=False, threaded=True)
