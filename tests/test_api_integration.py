import unittest
from unittest.mock import Mock, patch

from app import EXAMPLES, app
from nlp import nlp_service as service
from nlp.privacy_detector import detect_personal_data


class ProbabilityVector:
    def __init__(self, values):
        self._values = list(values)

    def argmax(self):
        return max(range(len(self._values)), key=self._values.__getitem__)

    def __getitem__(self, index):
        return self._values[index]


class ApiIntegrationTests(unittest.TestCase):
    def setUp(self):
        app.config["TESTING"] = True
        self.client = app.test_client()
        service.load_classifier.cache_clear()
        service.load_severity_model.cache_clear()

    def test_health_and_home_pages(self):
        health = self.client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json, {"status": "ok"})

        home = self.client.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertIn("text/html", home.content_type)
        page = home.get_data(as_text=True)
        for marker in ("report-form", "examples", "history-list", "theme-toggle", "print-result"):
            self.assertIn(marker, page)

    def test_examples_are_ready_to_analyze(self):
        response = self.client.get("/api/examples")
        self.assertEqual(response.status_code, 200)
        examples = response.json["examples"]
        self.assertEqual(len(examples), len(EXAMPLES))
        ids = [item["id"] for item in examples]
        self.assertEqual(len(ids), len(set(ids)))
        for example in examples:
            kinds = {match["type"] for match in detect_personal_data(example["report_text"])}
            self.assertTrue(kinds.isdisjoint({"email", "telephone", "matricule"}))
            privacy = self.client.post(
                "/api/detect-personal-data",
                json={"report_text": example["report_text"]},
            )
            self.assertEqual(privacy.status_code, 200)
            self.assertIn("masked_text", privacy.json)

    def test_privacy_detection_endpoint(self):
        text = "Mme Martin, email martin@example.fr"
        response = self.client.post("/api/detect-personal-data", json={"report_text": text})
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json["detected"])
        self.assertIn("[NOM]", response.json["masked_text"])
        self.assertIn("[E-MAIL]", response.json["masked_text"])
        self.assertNotIn("Martin", response.json["masked_text"])
        self.assertNotIn("value", response.json["matches"][0])

    def test_analyze_report_with_rules_fallback(self):
        with patch.object(service, "load_classifier", side_effect=Exception("offline")):
            with patch.object(service, "load_severity_model", side_effect=service.ModelUnavailableError("absent")):
                response = self.client.post(
                    "/api/analyze-report",
                    json={"report_text": "Un élève a frappé son camarade."},
                )
        self.assertEqual(response.status_code, 200)
        payload = response.json
        self.assertEqual(payload["disciplinary_level"], 3)
        self.assertEqual(payload["category"], "grave")
        self.assertEqual(payload["details"]["method"], "rules_fallback")
        self.assertEqual(payload["details"]["confidence_scope"], "sentiment")
        self.assertTrue(payload["details"]["requires_review"])
        self.assertIn("frappe", payload["details"]["severe_keyword"])

    def test_analyze_report_with_mocked_severity_model(self):
        classes = ["a_verifier", "grave", "hors_incident", "mineur", "modere"]
        model = Mock()
        model.classes_ = classes
        model.predict_proba.return_value = [ProbabilityVector([0.01, 0.02, 0.02, 0.90, 0.05])]
        classifier = Mock(return_value=[{"label": "3 stars", "score": 0.55}])
        classifier.tokenizer.return_value = {"input_ids": [0, 1, 2]}

        with patch.object(service, "load_classifier", return_value=classifier):
            with patch.object(service, "load_severity_model", return_value=model):
                response = self.client.post(
                    "/api/analyze-report",
                    json={"report_text": "Ce matin, un élève est arrivé en retard."},
                )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["category"], "mineur")
        self.assertEqual(response.json["disciplinary_level"], 1)
        self.assertEqual(response.json["details"]["method"], "tfidf_logistic_regression")
        self.assertEqual(response.json["details"]["stars"], 3)

    def test_end_to_end_example_then_analyze(self):
        examples = self.client.get("/api/examples").json["examples"]
        violence = next(item for item in examples if item["id"] == "violence")
        with patch.object(service, "load_classifier", side_effect=Exception("offline")):
            with patch.object(service, "load_severity_model", side_effect=service.ModelUnavailableError("absent")):
                analysis = self.client.post(
                    "/api/analyze-report",
                    json={"report_text": violence["report_text"]},
                )
        self.assertEqual(analysis.status_code, 200)
        self.assertEqual(analysis.json["report_text"], violence["report_text"])
        self.assertEqual(analysis.json["category"], "grave")
        self.assertEqual(analysis.json["disciplinary_level"], 3)

    def test_analyze_invalid_payloads(self):
        for payload in ([], {}, {"report_text": None}, {"report_text": 5},
                        {"report_text": "   "}, {"report_text": "x" * 10001}):
            with self.subTest(payload=payload):
                response = self.client.post("/api/analyze-report", json=payload)
                self.assertEqual(response.status_code, 400)

        broken = self.client.post("/api/analyze-report", data="{", content_type="application/json")
        self.assertEqual(broken.status_code, 400)

    def test_unknown_route_returns_404(self):
        response = self.client.get("/api/unknown")
        self.assertEqual(response.status_code, 404)

    def test_health_rejects_post(self):
        response = self.client.post("/api/health")
        self.assertEqual(response.status_code, 405)
        allowed_methods = response.headers["Allow"].split(", ")
        self.assertIn("GET", allowed_methods)

    def test_privacy_accepts_report_at_character_limit(self):
        text = "é" * 10_000
        response = self.client.post(
            "/api/detect-personal-data", json={"report_text": text}
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json, {
            "detected": False,
            "matches": [],
            "masked_text": text,
        })

    def test_privacy_rejects_report_over_character_limit(self):
        response = self.client.post(
            "/api/detect-personal-data", json={"report_text": "é" * 10_001}
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(
            response.json["error"],
            "Le signalement dépasse 10 000 caractères.",
        )

    def test_analyze_returns_503_when_model_is_unavailable(self):
        with patch(
            "app.classify_report_fr",
            side_effect=service.ModelUnavailableError("Modèle indisponible"),
        ):
            response = self.client.post(
                "/api/analyze-report",
                json={"report_text": "Un élève est arrivé en retard."},
            )

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json, {
            "error": "Modèle indisponible",
            "code": "model_unavailable",
        })


    def test_deployed_severity_model_when_present(self):
        if not service.SEVERITY_MODEL_PATH.exists():
            self.skipTest("modèle de gravité déployé absent")
        with patch.object(service, "load_classifier", side_effect=Exception("offline")):
            response = self.client.post(
                "/api/analyze-report",
                json={"report_text": "Un élève a frappé son camarade dans le couloir."},
            )
        self.assertEqual(response.status_code, 200)
        self.assertIn(response.json["category"], {
            "mineur", "modere", "grave", "a_verifier", "hors_incident",
        })
        self.assertIn(response.json["details"]["method"], {
            "tfidf_logistic_regression", "rules_fallback", "urgent_safety_rule", "context_abstention",
        })


if __name__ == "__main__":
    unittest.main()
