from transformers import pipeline
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)  # allow frontend requests

# Load Hugging Face emotion model
emotion_model = pipeline("text-classification", 
                         model="j-hartmann/emotion-english-distilroberta-base",
                         return_all_scores=True)

@app.route("/detect_emotion", methods=["POST"])
def detect_emotion():
    data = request.json
    text = data.get("message", "")

    results = emotion_model(text)[0]
    sorted_results = sorted(results, key=lambda x: x['score'], reverse=True)
    top_emotion = sorted_results[0]

    responses = {
        "joy": "I'm glad you're feeling good! 🌟 Keep it up!",
        "sadness": "I'm sorry you're feeling down. 💙 Want me to suggest a calming activity?",
        "anger": "I hear your frustration 😠. Sometimes deep breathing helps. Want to try?",
        "fear": "That sounds stressful 😟. Let’s go through a relaxation tip together.",
        "neutral": "Thanks for sharing. I'm here if you need to talk more."
    }

    bot_response = responses.get(top_emotion['label'].lower(), "I'm here to listen. 💬")

    return jsonify({
        "emotion": top_emotion['label'],
        "confidence": round(top_emotion['score'], 2),
        "response": bot_response
    })

if __name__ == "__main__":
    app.run(port=5000, debug=True)
