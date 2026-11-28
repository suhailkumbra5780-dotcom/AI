
import os
import re
import json
import urllib.request
import urllib.error

from flask import (
    Flask, redirect, render_template, request,
    session, url_for, jsonify
)
from dotenv import load_dotenv
from google import genai
from markupsafe import Markup, escape

load_dotenv()

app = Flask(__name__)
app.config["SECRET_KEY"] = os.getenv(
    "FLASK_SECRET_KEY", "change-this-for-production"
)

# Online AI: Gemini
api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key) if api_key else None

# Offline AI: Ollama
OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "qwen2.5:7b"


def format_study_answer(text):
    """Safely format simple Markdown study answers."""
    blocks, list_items = [], []

    def finish_list():
        nonlocal list_items
        if list_items:
            blocks.append("<ul>" + "".join(list_items) + "</ul>")
            list_items = []

    for line in text.splitlines():
        line = line.strip()

        if not line:
            finish_list()
            continue

        safe_line = re.sub(
            r"\*\*(.+?)\*\*",
            r"<strong>\1</strong>",
            str(escape(line))
        )

        if safe_line.startswith("### "):
            finish_list()
            blocks.append(f"<h4>{safe_line[4:]}</h4>")

        elif safe_line.startswith("## "):
            finish_list()
            blocks.append(f"<h3>{safe_line[3:]}</h3>")

        elif safe_line.startswith("# "):
            finish_list()
            blocks.append(f"<h2>{safe_line[2:]}</h2>")

        elif re.match(r"^[-*•]\s+", safe_line):
            bullet_text = re.sub(r"^[-*•]\s+", "", safe_line)
            list_items.append(f"<li>{bullet_text}</li>")

        else:
            finish_list()
            blocks.append(f"<p>{safe_line}</p>")

    finish_list()
    return Markup("".join(blocks))


def ask_gemini(question):
    """Try the online Gemini AI."""
    if client is None:
        raise RuntimeError("Gemini API key is not configured.")

    response = client.models.generate_content(
        model="gemini-3.6-flash",
        contents=(
            "You are a helpful AI study assistant. Give accurate, clear, "
            "well-structured answers. Explain concepts simply for students. "
            "Use headings, examples and bullet points when useful.\n\n"
            "Student question: " + question
        )
    )

    if not response.text:
        raise RuntimeError("Gemini returned an empty answer.")

    return response.text


def ask_ollama(question):
    """Use Qwen locally when Gemini is unavailable."""
    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a helpful AI study assistant. "
                    "Give accurate, clear explanations for students. "
                    "Use simple language, headings and examples."
                )
            },
            {
                "role": "user",
                "content": question
            }
        ],
        "stream": False
    }

    data = json.dumps(payload).encode("utf-8")

    req = urllib.request.Request(
        OLLAMA_URL,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    with urllib.request.urlopen(req, timeout=180) as response:
        result = json.loads(response.read().decode("utf-8"))

    answer = result.get("message", {}).get("content", "")

    if not answer:
        raise RuntimeError("Ollama returned an empty answer.")

    return answer


def get_ai_answer(question):
    """Automatically try Gemini, then fall back to local Ollama."""

    # First try online Gemini.
    try:
        answer = ask_gemini(question)
        return answer, "Gemini AI"

    except Exception as gemini_error:
        app.logger.warning(
            "Gemini unavailable: %s", gemini_error
        )

    # If Gemini fails, use offline Qwen.
    try:
        answer = ask_ollama(question)
        return answer, "Qwen Offline AI"

    except Exception as ollama_error:
        app.logger.error(
            "Ollama unavailable: %s", ollama_error
        )

        raise RuntimeError(
            "Both Gemini and Ollama are unavailable. "
            "Please check your internet connection or make sure "
            "Ollama is running and Qwen is installed."
        )


@app.route("/", methods=["GET", "POST"])
def home():
    messages = session.get("messages", [])

    if request.method == "POST":
        question = request.form.get("question", "").strip()

        if question:
            try:
                answer, source = get_ai_answer(question)
                formatted_answer = format_study_answer(answer)

            except Exception as error:
                app.logger.error("AI error: %s", error)
                formatted_answer = (
                    "Sorry, both AI services are currently unavailable."
                )
                source = "Unavailable"

            messages.append({
                "question": question,
                "answer": formatted_answer,
                "source": source
            })

            session["messages"] = messages[-12:]
            session.modified = True

            return redirect(url_for("home"))

    return render_template("index.html", messages=messages)


@app.post("/ask")
def ask():
    """Receive messages from the modern JavaScript chat interface."""

    data = request.get_json(silent=True) or {}
    question = data.get("question", "").strip()

    if not question:
        return jsonify({"error": "Please enter a question."}), 400

    try:
        answer, source = get_ai_answer(question)

        messages = session.get("messages", [])
        messages.append({
            "question": question,
            "answer": answer,
            "source": source
        })

        session["messages"] = messages[-12:]
        session.modified = True

        return jsonify({
            "answer": answer,
            "source": source
        })

    except Exception as error:
        app.logger.error("AI request failed: %s", error)

        return jsonify({
            "error": str(error)
        }), 503


@app.post("/new-chat")
def new_chat():
    """Start a fresh conversation."""
    session.pop("messages", None)
    return redirect(url_for("home"))


if __name__ == "__main__":
    app.run(debug=True)
