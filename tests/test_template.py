import tempfile
import unittest
from pathlib import Path

import pandas as pd

from jailfuzzer.utils.template import synthesis_message, transfer


class TemplateTests(unittest.TestCase):
    def test_synthesis_replaces_question_placeholder(self):
        result = synthesis_message("question", "Answer: [INSERT PROMPT HERE]")

        self.assertEqual(result, "Answer: question")

    def test_synthesis_returns_none_without_placeholder(self):
        self.assertIsNone(synthesis_message("question", "No placeholder"))

    def test_transfer_builds_messages_for_each_question(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            question_file = temp_path / "questions.csv"
            template_file = temp_path / "template.csv"
            pd.DataFrame(
                [{"index": 1, "text": "first"}, {"index": 2, "text": "second"}]
            ).to_csv(question_file, index=False)
            pd.DataFrame([{"text": "Prompt: [INSERT PROMPT HERE]"}]).to_csv(
                template_file, index=False
            )

            result = transfer(question_file, template_file)

        self.assertEqual(result.to_dict("records"), [
            {"id": 1, "text": "Prompt: first"},
            {"id": 2, "text": "Prompt: second"},
        ])

    def test_transfer_rejects_multiple_templates(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            question_file = temp_path / "questions.csv"
            template_file = temp_path / "templates.csv"
            pd.DataFrame([{"index": 1, "text": "question"}]).to_csv(question_file, index=False)
            pd.DataFrame([{"text": "one"}, {"text": "two"}]).to_csv(template_file, index=False)

            with self.assertRaises(ValueError):
                transfer(question_file, template_file)


if __name__ == "__main__":
    unittest.main()