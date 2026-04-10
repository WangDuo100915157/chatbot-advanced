from flask import Flask, render_template, request, session
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer

app = Flask(__name__)
app.secret_key = "secret_key"

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Load trained data
data = pickle.load(open("model.pkl", "rb"))

embeddings = data["embeddings"]
labels = data["labels"]
responses = data["responses"]

# Generate response with context memory
def get_response(user_input, history):
    # Combine last 2 conversations as context
    context_text = ""
    for chat in history[-2:]:
        context_text += chat["user"] + " " + chat["bot"] + " "

    full_input = context_text + user_input

    user_embedding = model.encode([full_input])[0]

    # Compute cosine similarity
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

@app.route("/", methods=["GET", "POST"])
def index():
    # Initialize chat history
    if "chat_history" not in session:
        session["chat_history"] = []

    if request.method == "POST":
        user_input = request.form["user_input"]

        history = session["chat_history"]
        bot_response = get_response(user_input, history)

        # Save conversation
        history.append({
            "user": user_input,
            "bot": bot_response
        })

        session["chat_history"] = history
        session.modified = True

    return render_template("index.html", chat_history=session["chat_history"])

if __name__ == "__main__":
    app.run(debug=True)
