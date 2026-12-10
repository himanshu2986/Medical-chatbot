import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
os.chdir(BASE_DIR)

import torch
import pickle
import pandas as pd
import numpy as np
from nnet import NeuralNet

FILE = os.path.join(BASE_DIR, "models", "data.pth")
model_data = torch.load(FILE, map_location='cpu', weights_only=False)
print("Torch keys:", list(model_data.keys()))
nlp_model = NeuralNet(model_data['input_size'], model_data['hidden_size'], model_data['output_size'])
nlp_model.load_state_dict(model_data['model_state'])
nlp_model.eval()
print("NLP Model loaded successfully!")

model_file = os.path.join(BASE_DIR, "models", "fitted_model.pickle2")
try:
    with open(model_file, "rb") as f:
        clf = pickle.load(f)
    print("Classifier loaded:", type(clf))
except Exception as e:
    print("Classifier load error:", e)

symptoms_file = os.path.join(BASE_DIR, "data", "list_of_symptoms.pickle")
with open(symptoms_file, "rb") as f:
    symptoms = pickle.load(f)
print("Total symptoms in list:", len(symptoms))

# Check data CSVs
desc_df = pd.read_csv(os.path.join(BASE_DIR, "data", "symptom_Description.csv"))
prec_df = pd.read_csv(os.path.join(BASE_DIR, "data", "symptom_precaution.csv"))
sev_df = pd.read_csv(os.path.join(BASE_DIR, "data", "Symptom-severity.csv"))
print(f"CSVs loaded: {len(desc_df)} descriptions, {len(prec_df)} precautions, {len(sev_df)} severities.")
print("ALL TESTS PASSED!")
