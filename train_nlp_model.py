import os
import json
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import nltk
from nltk.stem.porter import PorterStemmer

from nnet import NeuralNet
from nltk_utils import bag_of_words

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INTENTS_FILE = os.path.join(BASE_DIR, "intents.json")
OUTPUT_MODEL = os.path.join(BASE_DIR, "models", "data.pth")

stemmer = PorterStemmer()

# Load intents
with open(INTENTS_FILE, "r") as f:
    intents = json.load(f)

# Supplementary clinical colloquialisms for robust real-world comprehension
EXTRA_PATTERNS = {
    "high_fever": [
        "I have a high fever", "running a high fever", "burning up", "very hot body",
        "fever is very high", "got a bad fever", "high body temperature", "febrile",
        "fever and hot flashes", "temperature above 102", "severe fever"
    ],
    "headache": [
        "my head is pounding", "severe headache", "throbbing head", "bad head ache",
        "migraine pain", "head feels like exploding", "pain in temples", "head hurts badly"
    ],
    "chills": [
        "shivering with chills", "cold shivers", "teeth chattering cold", "body shaking from cold",
        "feeling chilly and cold", "severe chills", "cold shakes"
    ],
    "cough": [
        "coughing constantly", "bad dry cough", "coughing with phlegm", "persistent cough",
        "hacking cough", "cough won't stop", "chest cough"
    ],
    "joint_pain": [
        "aching joints", "knees and elbows hurt", "wrists and knees ache", "arthritic pain",
        "pain in all joints", "severe joint ache", "joints stiff and painful"
    ],
    "stomach_pain": [
        "stomach ache", "belly hurts badly", "cramps in stomach", "tummy ache",
        "sharp abdominal pain", "stomach is upset and painful", "gut ache"
    ],
    "fatigue": [
        "exhausted", "feeling completely drained", "no stamina", "chronic fatigue",
        "tired all the time", "extreme tiredness", "body feeling weak and tired"
    ],
    "vomiting": [
        "threw up several times", "vomited everything", "throwing up food",
        "severe vomiting", "puking frequently", "could not hold food down"
    ],
    "nausea": [
        "feeling sick to stomach", "queasy", "feel like throwing up", "nauseated",
        "constant nausea", "upset nauseous feeling"
    ],
    "chest_pain": [
        "tightness in chest", "chest pressure", "sharp pain in chest", "chest discomfort",
        "heavy sensation on chest", "pain radiating in chest"
    ],
    "breathlessness": [
        "cannot catch my breath", "short of breath", "gasping for air",
        "winded easily", "hard to inhale", "difficulty breathing"
    ],
    "skin_rash": [
        "rash breaking out", "red itchy rash", "skin breaking out in spots",
        "itchy red bumps on skin", "allergic rash", "hives on skin"
    ]
}

# Augment intents
for intent in intents["intents"]:
    tag = intent["tag"]
    if tag in EXTRA_PATTERNS:
        for p in EXTRA_PATTERNS[tag]:
            if p not in intent["patterns"]:
                intent["patterns"].append(p)

all_words = []
tags = []
xy = []

for intent in intents["intents"]:
    tag = intent["tag"]
    if tag not in tags:
        tags.append(tag)
    for pattern in intent["patterns"]:
        w = nltk.word_tokenize(pattern)
        all_words.extend(w)
        xy.append((w, tag))

# Stem and normalize words
ignore_words = ["?", "!", ".", ",", "'s", "i", "a", "the", "my", "me", "am"]
all_words = [stemmer.stem(w.lower()) for w in all_words if w not in ignore_words]
all_words = sorted(set(all_words))
tags = sorted(set(tags))

print(f"Vocabulary Size: {len(all_words)} unique stems")
print(f"Symptom Tags   : {len(tags)} clinical intents")
print(f"Training Pairs : {len(xy)} pattern instances")

# Create training vectors
X_train = []
y_train = []

for (pattern_sentence, tag) in xy:
    bag = bag_of_words(pattern_sentence, all_words)
    X_train.append(bag)
    label = tags.index(tag)
    y_train.append(label)

X_train = np.array(X_train, dtype=np.float32)
y_train = np.array(y_train, dtype=np.int64)


class ChatDataset(Dataset):
    def __init__(self, x_data, y_data):
        self.n_samples = len(x_data)
        self.x_data = x_data
        self.y_data = y_data

    def __getitem__(self, index):
        return self.x_data[index], self.y_data[index]

    def __len__(self):
        return self.n_samples


# Hyperparameters
num_epochs = 300
batch_size = 32
learning_rate = 0.003
input_size = len(all_words)
hidden_size = 64
output_size = len(tags)

dataset = ChatDataset(X_train, y_train)
train_loader = DataLoader(dataset=dataset, batch_size=batch_size, shuffle=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = NeuralNet(input_size, hidden_size, output_size).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.5)

print("\nStarting PyTorch NLP Training...")
model.train()
for epoch in range(num_epochs):
    total_loss = 0
    correct = 0
    total = 0
    for words, labels in train_loader:
        words = words.to(device)
        labels = labels.to(device)

        outputs = model(words)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    scheduler.step()

    if (epoch + 1) % 50 == 0 or epoch == num_epochs - 1:
        acc = (correct / total) * 100
        print(f"Epoch [{epoch+1:3d}/{num_epochs}] | Loss: {total_loss/len(train_loader):.4f} | Training Accuracy: {acc:.2f}%")

# Save checkpoint
data = {
    "model_state": model.state_dict(),
    "input_size": input_size,
    "hidden_size": hidden_size,
    "output_size": output_size,
    "all_words": all_words,
    "tags": tags
}

torch.save(data, OUTPUT_MODEL)
print(f"\nSaved retrained NLP model checkpoint to: {OUTPUT_MODEL}")
