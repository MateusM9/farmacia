from flask import Flask, render_template, request, jsonify
from transformers import pipeline

app = Flask(__name__)

# Carrega modelo de IA simples
chatbot = pipeline("text-generation", model="distilgpt2")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    user_message = request.json["message"]
    
    response = chatbot(
        user_message,
        max_length=100,
        num_return_sequences=1
    )
    
    bot_reply = response[0]["generated_text"]
    
    return jsonify({"reply": bot_reply})

if __name__ == "__main__":
    app.run(debug=True)
