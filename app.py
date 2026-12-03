from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from nlp.nlp_service import classify_report_fr, ModelUnavailableError
import os

app = Flask(__name__)
CORS(app)  # autorise React à communiquer avec Flask

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"}), 200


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
    return jsonify({
        "report_text": data["report_text"],
        "disciplinary_level": result["level"],
        "category": result["label"],
        "details": {"confidence": result["confidence"], "model": result["model"],
                    "sentiment_model": result["sentiment_model"],
                    "requires_review": result["requires_review"],
                    "stars": result["stars"], "confidence_scope": result["confidence_scope"],
                    "severity_confidence": result["severity_confidence"],
                    "severity_model": result["severity_model"], "method": result["method"],
                    "severe_keyword": result["severe_keyword"], "reason": result["reason"],
                    "matched_keywords": result["matched_keywords"],
                    "contextual_mentions": result["contextual_mentions"]}
    }), 200


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.getenv("PORT", "5000")),
        debug=False,
    )
