import json
import pickle
from sentence_transformers import SentenceTransformer

# Load intents file
with open("intents.json") as f:
    intents = json.load(f)

# Load pretrained sentence embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

sentences = []
labels = []
responses = {}

# Prepare training data
for intent in intents["intents"]:
    tag = intent["tag"]
    responses[tag] = intent["responses"]

    for pattern in intent["patterns"]:
        sentences.append(pattern)
        labels.append(tag)

# Convert text to embeddings
embeddings = model.encode(sentences)

# Save processed data
data = {
    "embeddings": embeddings,
    "labels": labels,
    "responses": responses
}

with open("model.pkl", "wb") as f:
    pickle.dump(data, f)

print("Training complete. Model saved.")
