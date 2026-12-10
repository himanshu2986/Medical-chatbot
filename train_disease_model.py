import os
import pickle
import random
from itertools import combinations
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.naive_bayes import ComplementNB
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

# 1. Load clean symptoms list
symptoms_file = os.path.join(DATA_DIR, "list_of_symptoms.pickle")
with open(symptoms_file, "rb") as f:
    symptoms_list = pickle.load(f)

# Ensure extra_marital_contacts is excluded
symptoms_list = [s for s in symptoms_list if s != "extra_marital_contacts"]
with open(symptoms_file, "wb") as f:
    pickle.dump(symptoms_list, f)

print(f"Loaded {len(symptoms_list)} clean clinical symptoms.")

# 2. Load clean dataset
dataset_file = os.path.join(DATA_DIR, "dataset.csv")
df = pd.read_csv(dataset_file)
# Filter out any lingering AIDS records
df = df[df['Disease'].str.strip().str.upper() != 'AIDS']
df.to_csv(dataset_file, index=False)

diseases = sorted(df['Disease'].str.strip().unique())
print(f"Loaded dataset with {len(df)} rows across {len(diseases)} clean medical diseases.")
print(f"AIDS confirmed present in dataset: {'AIDS' in diseases}")

# 3. Build symptom profile per disease
disease_symptom_profiles = {}
for d in diseases:
    sub = df[df['Disease'].str.strip() == d]
    syms = set()
    for col in df.columns[1:]:
        for val in sub[col]:
            if pd.notna(val) and str(val).strip():
                clean_sym = str(val).strip()
                if clean_sym in symptoms_list:
                    syms.add(clean_sym)
    disease_symptom_profiles[d] = sorted(syms)

# 4. Generate Augmented Clinical Training Set (Full rows + Realistic 1/2/3/4-symptom Subsets)
X_list = []
y_list = []

# A. Add all original full-length rows
for _, row in df.iterrows():
    d = str(row['Disease']).strip()
    row_syms = set(str(row[c]).strip() for c in df.columns[1:] if pd.notna(row[c]))
    vec = [1 if s in row_syms else 0 for s in symptoms_list]
    X_list.append(vec)
    y_list.append(d)

# B. Add clinical subsets for each disease
random.seed(42)
for d, profile in disease_symptom_profiles.items():
    p_len = len(profile)
    if p_len == 0:
        continue

    # Single symptoms (cardinal presentations) - repeat 5 times to establish prior probability
    for s in profile:
        vec = [1 if sym == s else 0 for sym in symptoms_list]
        for _ in range(5):
            X_list.append(vec)
            y_list.append(d)

    # Co-occurring pairs (e.g. fever + chills, stomach pain + acidity)
    pair_combs = list(combinations(profile, min(2, p_len)))
    if len(pair_combs) > 25:
        pair_combs = random.sample(pair_combs, 25)
    for p in pair_combs:
        vec = [1 if sym in p else 0 for sym in symptoms_list]
        for _ in range(3):
            X_list.append(vec)
            y_list.append(d)

    # Co-occurring triplets
    triplet_combs = list(combinations(profile, min(3, p_len)))
    if len(triplet_combs) > 20:
        triplet_combs = random.sample(triplet_combs, 20)
    for t in triplet_combs:
        vec = [1 if sym in t else 0 for sym in symptoms_list]
        for _ in range(2):
            X_list.append(vec)
            y_list.append(d)

X = np.array(X_list, dtype=np.int32)
y = np.array(y_list)

print(f"\nConstructed Augmented Clinical Training Dataset:")
print(f"Total Training Samples: {X.shape[0]} (augmented across sparse and full presentations)")
print(f"Features (Symptoms)   : {X.shape[1]}")
print(f"Classes (Diseases)    : {len(np.unique(y))}")

# 5. Train Calibrated Soft-Voting Ensemble Model
print("\nTraining Calibrated Multi-Model Ensemble (Random Forest + Complement Naive Bayes + Logistic Regression)...")

rf = RandomForestClassifier(n_estimators=120, max_features='sqrt', random_state=42, n_jobs=-1)
nb = ComplementNB(alpha=0.4)
lr = LogisticRegression(max_iter=600, C=1.0, random_state=42)

# Weight models appropriately: RF for complex patterns, NB for sparse priors, LR for linear margins
ensemble = VotingClassifier(
    estimators=[('rf', rf), ('nb', nb), ('lr', lr)],
    voting='soft',
    weights=[2.0, 1.5, 1.0]
)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42)
ensemble.fit(X_train, y_train)

test_acc = accuracy_score(y_test, ensemble.predict(X_test))
print(f"Ensemble Validation Accuracy: {test_acc * 100:.2f}%")

# Fit on full augmented data for deployment
print("Fitting final model on complete augmented dataset...")
ensemble.fit(X, y)

# 6. Save model weights
out_file1 = os.path.join(MODELS_DIR, "fitted_model.pickle2")
out_file2 = os.path.join(MODELS_DIR, "fitted_model.pickle")

with open(out_file1, "wb") as f:
    pickle.dump(ensemble, f)

with open(out_file2, "wb") as f:
    pickle.dump(ensemble, f)

print(f"\nSaved properly trained model to:")
print(f"  - {out_file1}")
print(f"  - {out_file2}")

# 7. Verification Test Suite on Sparse & Clinical Inputs
print("\n--- Clinical Verification Tests ---")
test_cases = [
    ["high_fever"],
    ["high_fever", "chills"],
    ["high_fever", "chills", "vomiting"],
    ["itching", "skin_rash"],
    ["stomach_pain", "acidity"],
    ["cough", "chest_pain", "breathlessness"]
]

for tc in test_cases:
    t_vec = np.array([[1 if s in tc else 0 for s in symptoms_list]], dtype=np.int32)
    probs = ensemble.predict_proba(t_vec)[0]
    top_indices = np.argsort(probs)[::-1][:3]
    top_results = [(ensemble.classes_[i], round(float(probs[i])*100, 1)) for i in top_indices]
    print(f"Symptoms: {tc} -> Top 3: {top_results}")
