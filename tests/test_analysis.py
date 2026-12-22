import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import pandas as pd
from analyze import extract_phones, extract_urls, count_keywords, features, parse_sms, deduplicate, analyze


class FeatureTests(unittest.TestCase):
    def test_phone_boundary(self):
        self.assertEqual(extract_phones("Contact 01234567890 today."), ["01234567890"])
        self.assertEqual(extract_phones("ID 12345678901234567890"), [])

    def test_url(self):
        self.assertEqual(extract_urls("Go to https://example.com/a."), ["https://example.com/a"])
        self.assertEqual(extract_urls("http://wap."), [])

    def test_keyword_case_and_boundary(self):
        self.assertEqual(count_keywords("FREE free freedom")["free"], 2)
        self.assertEqual(features("Claim now!")["exclamation_count"], 1)

    def test_parse(self):
        self.assertEqual(parse_sms("ham\thello\nspam\tclaim now\n")["label"].tolist(), ["ham", "spam"])
        with self.assertRaises(ValueError):
            parse_sms("invalid")

    def test_deduplication(self):
        df = pd.DataFrame({"label": ["spam", "spam", "ham", "ham", "spam"],
                           "message": ["Claim", " claim ", "Conflicting", "hello", "conflicting"]})
        self.assertEqual(len(deduplicate(df)), 2)

    def test_end_to_end(self):
        rows = [("ham", f"meeting at noon {i}") for i in range(20)]
        rows += [("spam", f"FREE claim message {i}!") for i in range(20)]
        frame = pd.DataFrame(rows, columns=["label", "message"])
        with TemporaryDirectory() as directory:
            summary = analyze(frame, Path(directory))
            self.assertEqual(summary["source_messages"], 40)
            self.assertTrue((Path(directory) / "model_metrics.csv").exists())
            self.assertNotIn("message", pd.read_csv(Path(directory) / "message_features.csv").columns)


if __name__ == "__main__":
    unittest.main()
