import unittest
from unittest.mock import Mock, patch

from nlp import nlp_service as service


class ProbabilityVector:
    def __init__(self, values):
        self._values = list(values)

    def argmax(self):
        return max(range(len(self._values)), key=self._values.__getitem__)

    def __getitem__(self, index):
        return self._values[index]


def severity_model(label, confidence=0.91):
    classes = ["a_verifier", "grave", "hors_incident", "mineur", "modere"]
    scores = [0.02] * len(classes)
    scores[classes.index(label)] = confidence
    model = Mock()
    model.classes_ = classes
    model.predict_proba.return_value = [ProbabilityVector(scores)]
    return model


def sentiment_classifier(stars=1, score=0.82, token_count=8):
    classifier = Mock(return_value=[{"label": f"{stars} star", "score": score}])
    classifier.tokenizer.return_value = {"input_ids": list(range(token_count))}
    return classifier


class ValidateTextTests(unittest.TestCase):
    def test_rejects_empty_and_oversized_values(self):
        for value in (None, "", "   ", 12, "x" * 10001):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    service.validate_text(value)

    def test_strips_valid_text(self):
        self.assertEqual(service.validate_text("  Un incident.  "), "Un incident.")


class KeywordAndSafetyTests(unittest.TestCase):
    def test_keyword_levels(self):
        self.assertEqual(service.assess_keywords("Il est en retard.")[0], 1)
        self.assertEqual(service.assess_keywords("Il a insulté un camarade.")[0], 2)
        self.assertEqual(service.assess_keywords("Il a frappé un camarade.")[0], 3)

    def test_negated_keyword_is_ignored(self):
        level, matches, ignored = service.assess_keywords("Il n'a pas frappé son camarade.")
        self.assertIsNone(level)
        self.assertEqual(matches, [])
        self.assertTrue(ignored)

    def test_urgent_abstention_ignores_negation(self):
        self.assertIsNone(service.detect_urgent_abstention("Aucune arme n'a été vue."))
        self.assertIsNotNone(service.detect_urgent_abstention("Un élève a un couteau dans le sac."))


class ClassifyReportUnitTests(unittest.TestCase):
    def setUp(self):
        service.load_classifier.cache_clear()
        service.load_severity_model.cache_clear()

    def test_uses_severity_model_when_confident(self):
        with patch.object(service, "load_classifier", return_value=sentiment_classifier()):
            with patch.object(service, "load_severity_model", return_value=severity_model("grave")):
                result = service.classify_report_fr("Un élève a bousculé un camarade.")
        self.assertEqual(result["label"], "grave")
        self.assertEqual(result["level"], 3)
        self.assertEqual(result["method"], "tfidf_logistic_regression")
        self.assertEqual(result["stars"], 1)
        self.assertTrue(result["requires_review"])

    def test_falls_back_to_rules_when_model_confidence_is_low(self):
        with patch.object(service, "load_classifier", side_effect=Exception("offline")):
            with patch.object(service, "load_severity_model", return_value=severity_model("mineur", 0.21)):
                result = service.classify_report_fr("Il a donne des coups à son camarade.")
        self.assertEqual(result["label"], "grave")
        self.assertEqual(result["level"], 3)
        self.assertEqual(result["method"], "rules_fallback")
        self.assertIsNone(result["stars"])

    def test_falls_back_to_rules_when_severity_model_missing(self):
        with patch.object(service, "load_classifier", side_effect=Exception("offline")):
            with patch.object(service, "load_severity_model", side_effect=service.ModelUnavailableError("absent")):
                result = service.classify_report_fr("Il est en retard.")
        self.assertEqual(result["label"], "mineur")
        self.assertEqual(result["method"], "rules_fallback")

    def test_urgent_rule_overrides_model(self):
        with patch.object(service, "load_classifier", return_value=sentiment_classifier(3, 0.5)):
            with patch.object(service, "load_severity_model", return_value=severity_model("mineur")):
                result = service.classify_report_fr("Un élève a un couteau dans le sac.")
        self.assertEqual(result["label"], "a_verifier")
        self.assertIsNone(result["level"])
        self.assertEqual(result["method"], "urgent_safety_rule")

    def test_context_abstention_for_negated_only_mentions(self):
        with patch.object(service, "load_classifier", side_effect=Exception("offline")):
            with patch.object(service, "load_severity_model", return_value=severity_model("grave")):
                result = service.classify_report_fr("Il n'a pas frappé son camarade.")
        self.assertEqual(result["label"], "hors_incident")
        self.assertEqual(result["method"], "context_abstention")

    def test_long_sentiment_sequence_is_skipped_not_raised(self):
        classifier = sentiment_classifier(token_count=513)
        with patch.object(service, "load_classifier", return_value=classifier):
            with patch.object(service, "load_severity_model", side_effect=service.ModelUnavailableError("absent")):
                result = service.classify_report_fr("Il est en retard.")
        self.assertEqual(result["label"], "mineur")
        self.assertIsNone(result["stars"])
        classifier.assert_not_called()


if __name__ == "__main__":
    unittest.main()
