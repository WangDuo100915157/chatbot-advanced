# 🧠 Advanced AI Chatbot (Semantic + Context-Aware)

## Overview

This project is an advanced AI chatbot built with semantic understanding and context awareness. Unlike traditional rule-based chatbots, this system uses sentence embeddings to understand the meaning of user input and generate more intelligent responses.

The chatbot is deployed as a web application using Flask and features a clean chat interface with conversation history and auto-scrolling.

---

## Features

- Semantic understanding using sentence embeddings
- Context-aware responses (last 2 conversation turns)
- Chat-style UI with message bubbles
- Conversation history stored in session
- Auto-scrolling chat window
- Fast response using cosine similarity

---

## Tech Stack

- Python
- Flask
- Sentence Transformers (all-MiniLM-L6-v2)
- NumPy
- HTML + CSS

---

## Project Structure

chatbot-advanced/
├── app.py
├── train.py
├── intents.json
├── templates/
│   └── index.html
├── requirements.txt
├── README.md
└── .gitignore

---

## Installation

git clone https://github.com/your-username/chatbot-advanced.git
cd chatbot-advanced

python3 -m venv venv
source venv/bin/activate

pip install -r requirements.txt

---

## Training

python train.py

This will generate the model.pkl file.

---

## Run

python app.py

Then open your browser:

http://127.0.0.1:5000

---

## How It Works

1. User input is converted into a sentence embedding.
2. The system compares it with precomputed embeddings.
3. Cosine similarity is used to find the closest match.
4. The chatbot selects a response from the matched intent.
5. Recent conversation history is included for better context.

---

## Example

User:
I feel really bad today

Bot:
I understand. Stay strong!

---

## Future Improvements

- Add long-term memory
- Improve UI design
- Add typing animation
- Deploy online
- Integrate external AI APIs

---

## Author

Wang Duo
