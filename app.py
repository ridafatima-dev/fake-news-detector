from flask import Flask, render_template, request, redirect, url_for, jsonify
import requests
from bs4 import BeautifulSoup
import os

from database import init_db, insert_feedback, fetch_recent_feedback
from model_utils import load_model, predict, MODEL_PATH

app = Flask(__name__)
init_db()

def scrape_url(url: str):
    try:
        res = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
        soup = BeautifulSoup(res.text, "html.parser")
        paragraphs = soup.find_all("p")
        content = " ".join([p.get_text(" ", strip=True) for p in paragraphs])
        return content.strip()
    except Exception:
        return ""

# Load model if exists
pipe = None
if os.path.exists(MODEL_PATH):
    pipe = load_model()
else:
    print("model.joblib not found. Run: python train.py")

@app.route("/", methods=["GET", "POST"])
def index():
    global pipe
    prediction = None
    probabilities = None
    user_text = ""
    input_type = "text"
    url = ""

    if request.method == "POST":
        input_type = request.form.get("input_type", "text")
        raw_input = (request.form.get("news_input", "") or "").strip()

        # optional hidden url from frontend
        source_url = (request.form.get("source_url", "") or "").strip()

        if input_type == "url":
            url = source_url or raw_input
            user_text = scrape_url(url)
        else:
            user_text = raw_input
            url = ""

        if pipe is None:
            prediction = "MODEL_NOT_READY"
            probabilities = {"real": 0.0, "fake": 0.0}
        elif user_text.strip():
            label, p_real, p_fake = predict(pipe, user_text, url=url)
            prediction = label
            probabilities = {"real": round(p_real, 3), "fake": round(p_fake, 3)}

    return render_template(
        "index.html",
        prediction=prediction,
        probabilities=probabilities,
        user_text=user_text,
    )

@app.post("/feedback")
def feedback():
    user_label = request.form.get("user_label")  # REAL / FAKE
    input_type = request.form.get("input_type", "text")
    url = request.form.get("url", "")
    text = request.form.get("text", "")

    predicted_label = request.form.get("predicted_label", "")
    p_real = float(request.form.get("p_real", "0") or 0)
    p_fake = float(request.form.get("p_fake", "0") or 0)

    if user_label in ("REAL", "FAKE") and text.strip():
        insert_feedback(
            input_type=input_type,
            url=url,
            text=text,
            predicted_label=predicted_label,
            p_real=p_real,
            p_fake=p_fake,
            user_label=user_label
        )
    return redirect(url_for("index"))

@app.get("/admin/feedback")
def admin_feedback():
    rows = fetch_recent_feedback(limit=100)
    return jsonify({
        "count": len(rows),
        "rows": rows
    })

if __name__ == "__main__":
    app.run(debug=True)