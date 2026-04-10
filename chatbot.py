import pickle
import numpy as np
from sentence_transformers import SentenceTransformer

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Load trained data
data = pickle.load(open("model.pkl", "rb"))

embeddings = data["embeddings"]
labels = data["labels"]
responses = data["responses"]

def get_response(user_input):
    # Encode user input
    user_embedding = model.encode([user_input])[0]

    # Cosine similarity
    similarities = np.dot(embeddings, user_embedding) / (
        np.linalg.norm(embeddings, axis=1) * np.linalg.norm(user_embedding)
    )

    best_idx = np.argmax(similarities)
    best_score = similarities[best_idx]
    tag = labels[best_idx]

    # Confidence threshold
    if best_score < 0.5:
        return "Sorry, I don't understand."

    return np.random.choice(responses[tag])

print("Advanced Chatbot is running! Type 'quit' to exit.")

while True:
    user_input = input("You: ")

    if user_input.lower() == "quit":
        break

    response = get_response(user_input)
    print("Bot:", response)
