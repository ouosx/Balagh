import unittest
from unittest.mock import Mock, patch

from app import app
from nlp import nlp_service as service
from nlp.privacy_detector import detect_personal_data, mask_personal_data


class ReportAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()
        service.load_classifier.cache_clear()

    def test_invalid_requests(self):
        for payload in ([], {}, {"report_text": None}, {"report_text": 5},
                        {"report_text": "   "}, {"report_text": "x" * 10001}):
            with self.subTest(payload_type=type(payload)):
                self.assertEqual(self.client.post('/api/analyze-report', json=payload).status_code, 400)
        self.assertEqual(self.client.post('/api/analyze-report', data='{', content_type='application/json').status_code, 400)

    def test_missing_model(self):
        with patch.object(service, 'load_classifier', side_effect=service.ModelUnavailableError('Indisponible')):
            with patch.object(service, 'load_severity_model', side_effect=service.ModelUnavailableError('Indisponible')):
                response = self.client.post('/api/analyze-report', json={"report_text": "Un incident."})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json['category'], 'a_verifier')
        self.assertEqual(response.json['details']['method'], 'rules_fallback')

    def test_rules_and_api(self):
        cases = [
            ("L'élève a beaucoup participé.", None),
            ("Aucune violence n'a été constatée.", None),
            ("Il n'a pas frappé son camarade.", None),
            ("Aucune arme, mais il a frappé son camarade.", 3),
            ("Il est en retard.", 1),
            ("Il a INSULTÉ son professeur.", 2),
            ("Il a donne des coups à son camarade.", 3),
            ("Ce cours était horrible.", None),
            ("Il est en retard. La blessure est accidentelle.", None),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                classifier = Mock(return_value=[{"label": "1 star", "score": 0.82}])
                classifier.tokenizer.return_value = {"input_ids": [0, 1, 2]}
                with patch.object(service, 'load_classifier', return_value=classifier):
                    with patch.object(service, 'load_severity_model', side_effect=service.ModelUnavailableError('absent')):
                        response = self.client.post('/api/analyze-report', json={"report_text": text})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json['disciplinary_level'], expected)
                self.assertEqual(response.json['details']['confidence_scope'], 'sentiment')
                self.assertEqual(response.json['details']['stars'], 1)
                self.assertEqual(response.json['details']['model'], service.SEVERITY_MODEL_ID)

    def test_context_scope_regressions(self):
        cases = [
            ("Il a frappé un camarade sans raison.", 3),
            ("Sans raison, il a frappé un camarade.", 3),
            ("Il a frappé sans provoquer de blessure.", 3),
            ("Il n’a pas frappé son camarade.", None),
            ("Il n'a jamais frappé son camarade.", None),
            ("Il est parti sans frapper personne.", None),
            ("Ni violence ni insulte n'ont été constatées.", None),
            ("Aucune violence, mais il a insulté son camarade.", 2),
            ("Il n'a pas frappé et il a insulté son camarade.", 2),
            ("Il a insulté un camarade sans violence.", 2),
            ("Il n'a pas seulement frappé : il a aussi insulté.", 3),
            ("La violence n'est pas confirmée.", None),
            ("Le professeur a lu un texte sur la violence.", None),
            ("Le texte du signalement indique qu'il a frappé un élève.", 3),
            ("Il a crié « je vais te frapper ».", 3),
            ("Il a frappé accidentellement un camarade.", None),
            ("Il n'a pas frappé. Ensuite il a frappé un camarade.", 3),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(service.assess_keywords(text)[0], expected)

    def test_context_explanations_and_unique_mentions(self):
        level, matches, ignored = service.assess_keywords("Il a frappé sans provoquer de blessure.")
        self.assertEqual(level, 3)
        self.assertEqual(len(matches), 1)
        self.assertEqual(ignored[0]['context_reason'], 'negation')
        self.assertEqual(ignored[0]['keyword'], 'blessure')

    def test_long_token_sequence_not_truncated(self):
        classifier = Mock()
        classifier.tokenizer.return_value = {"input_ids": list(range(513))}
        with patch.object(service, 'load_classifier', return_value=classifier):
            with patch.object(service, 'load_severity_model', side_effect=service.ModelUnavailableError('absent')):
                result = service.classify_report_fr('Texte long')
        self.assertEqual(result['label'], 'a_verifier')
        self.assertIsNone(result['stars'])
        classifier.assert_not_called()

    def test_personal_data_detection_and_api(self):
        text = "Mme Dupont, matricule ETU-1234, téléphone 06 12 34 56 78, email dupont@example.fr"
        matches = detect_personal_data(text)
        kinds = {match["type"] for match in matches}
        self.assertTrue({"nom", "matricule", "telephone", "email"}.issubset(kinds))

        masked = mask_personal_data(text)
        self.assertNotIn("Dupont", masked)
        self.assertNotIn("06 12 34 56 78", masked)
        self.assertNotIn("dupont@example.fr", masked)
        self.assertIn("[NOM]", masked)

        response = self.client.post('/api/detect-personal-data', json={"report_text": text})
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json["detected"])
        self.assertNotIn("value", response.json["matches"][0])

    def test_examples_endpoint(self):
        response = self.client.get("/api/examples")
        self.assertEqual(response.status_code, 200)
        examples = response.json["examples"]
        self.assertGreaterEqual(len(examples), 4)
        for example in examples:
            self.assertIn("id", example)
            self.assertIn("title", example)
            self.assertIn("report_text", example)
            self.assertTrue(example["report_text"].strip())

    def test_personal_data_detection_invalid_requests(self):
        for payload in ([], {}, {"report_text": None}, {"report_text": 123}):
            with self.subTest(payload=payload):
                response = self.client.post('/api/detect-personal-data', json=payload)
                self.assertEqual(response.status_code, 400)

        response = self.client.post(
            '/api/detect-personal-data',
            json={"report_text": "x" * 10001},
        )
        self.assertEqual(response.status_code, 400)


if __name__ == '__main__':
    unittest.main()
