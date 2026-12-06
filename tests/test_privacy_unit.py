import unittest

from nlp.privacy_detector import detect_personal_data, mask_personal_data


class PrivacyDetectorUnitTests(unittest.TestCase):
    def test_non_string_returns_empty(self):
        self.assertEqual(detect_personal_data(None), [])
        self.assertEqual(detect_personal_data(12), [])

    def test_clean_text_has_no_matches(self):
        text = "Pendant la récréation, un élève a insulté un camarade."
        self.assertEqual(detect_personal_data(text), [])
        self.assertEqual(mask_personal_data(text), text)

    def test_detects_email_phone_matricule_and_name(self):
        text = "Mme Dupont, matricule ETU-1234, téléphone 06 12 34 56 78, email dupont@example.fr"
        kinds = {match["type"] for match in detect_personal_data(text)}
        self.assertEqual(kinds, {"nom", "matricule", "telephone", "email"})
        for match in detect_personal_data(text):
            self.assertNotIn("value", match)
            self.assertIn(match["type"], {"nom", "matricule", "telephone", "email"})
            self.assertLess(match["start"], match["end"])

    def test_mask_replaces_detected_spans(self):
        text = "Contacter Mme Dupont au 06 12 34 56 78 ou dupont@example.fr"
        masked = mask_personal_data(text)
        self.assertNotIn("Dupont", masked)
        self.assertNotIn("06 12 34 56 78", masked)
        self.assertNotIn("dupont@example.fr", masked)
        self.assertIn("[NOM]", masked)
        self.assertIn("[TÉLÉPHONE]", masked)
        self.assertIn("[E-MAIL]", masked)

    def test_mask_replaces_repeated_email_addresses(self):
        text = "Contact : TEST@example.com ou TEST@example.com."
        self.assertEqual(
            mask_personal_data(text),
            "Contact : [E-MAIL] ou [E-MAIL].",
        )

    
    def test_matches_are_sorted_and_unique(self):
        text = "dupont@example.fr et encore dupont@example.fr"
        matches = detect_personal_data(text)
        starts = [item["start"] for item in matches]
        self.assertEqual(starts, sorted(starts))
        keys = [(item["type"], item["start"], item["end"]) for item in matches]
        self.assertEqual(len(keys), len(set(keys)))


if __name__ == "__main__":
    unittest.main()
