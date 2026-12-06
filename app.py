from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from nlp.nlp_service import classify_report_fr, ModelUnavailableError
from nlp.privacy_detector import detect_personal_data, mask_personal_data
import os

app = Flask(__name__)
CORS(app)  # autorise React à communiquer avec Flask

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")


EXAMPLES = [
    {
        "id": "retard",
        "title": "Retard",
        "category_hint": "mineur",
        "report_text": (
            "Ce matin, un élève est arrivé en retard de quinze minutes "
            "en cours de mathématiques, sans autre incident."
        ),
    },
    {
        "id": "insulte",
        "title": "Insulte",
        "category_hint": "modere",
        "report_text": (
            "Pendant la récréation, un élève a insulté un camarade "
            "devant plusieurs témoins."
        ),
    },
    {
        "id": "violence",
        "title": "Violence",
        "category_hint": "grave",
        "report_text": (
            "Dans le couloir après le cours, un élève a frappé un camarade "
            "et l'a fait tomber."
        ),
    },
    {
        "id": "hors_incident",
        "title": "Hors incident",
        "category_hint": "hors_incident",
        "report_text": "L'élève a beaucoup participé au cours aujourd'hui.",
    },
]


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"}), 200


@app.route("/api/examples", methods=["GET"])
def examples():
    return jsonify({"examples": EXAMPLES}), 200


@app.route("/api/detect-personal-data", methods=["POST"])
def detect_personal_data_route():
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not isinstance(data.get("report_text"), str):
        return jsonify({"error": "Un champ report_text de type chaîne est requis."}), 400

    text = data["report_text"]
    if len(text) > 10000:
        return jsonify({"error": "Le signalement dépasse 10 000 caractères."}), 400

    matches = detect_personal_data(text)
    return jsonify({
        "detected": bool(matches),
        "matches": matches,
        "masked_text": mask_personal_data(text),
    }), 200


def build_analysis_response(report_text, result):
    return {
        "report_text": report_text,
        "disciplinary_level": result["level"],
        "category": result["label"],
        "details": {
            "confidence": result["confidence"],
            "model": result["model"],
            "sentiment_model": result["sentiment_model"],
            "requires_review": result["requires_review"],
            "stars": result["stars"],
            "confidence_scope": result["confidence_scope"],
            "severity_confidence": result["severity_confidence"],
            "severity_model": result["severity_model"],
            "method": result["method"],
            "severe_keyword": result["severe_keyword"],
            "reason": result["reason"],
            "matched_keywords": result["matched_keywords"],
            "contextual_mentions": result["contextual_mentions"],
        },
    }


@app.route("/api/analyze-report", methods=["POST"])
def analyze_report():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Un objet JSON est requis."}), 400

    try:
        result = classify_report_fr(data.get("report_text"))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except ModelUnavailableError as exc:
        return jsonify({"error": str(exc), "code": "model_unavailable"}), 503

    return jsonify(build_analysis_response(data["report_text"], result)), 200


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.getenv("PORT", "5000")),
        debug=False,
    )
