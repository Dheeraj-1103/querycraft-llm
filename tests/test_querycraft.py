"""Unit tests for QueryCraft LLM helpers and configuration."""

from __future__ import annotations

import unittest

from querycraft.config import CONFIG, ProjectConfig
from querycraft.data import SYSTEM_PROMPT, build_prompt, format_as_chat
from querycraft.metrics import (
    compute_text_metrics,
    exact_match,
    normalise_sql,
    strip_markdown_fences,
)


class TestQueryCraft(unittest.TestCase):
    def test_config_defaults(self) -> None:
        cfg = ProjectConfig()
        self.assertEqual(cfg.base_model_id, "Qwen/Qwen2.5-1.5B-Instruct")
        self.assertEqual(cfg.lora_r, 16)
        self.assertEqual(cfg.lora_alpha, 32)
        self.assertIn("q_proj", CONFIG.lora_target_modules)

    def test_normalise_and_exact_match(self) -> None:
        a = "  SELECT   COUNT(*)  FROM employees WHERE department = 'sales';  "
        b = "select count(*) from employees where department = 'sales'"
        self.assertEqual(normalise_sql(a), b)
        self.assertTrue(exact_match(a, b))

    def test_strip_markdown_fences(self) -> None:
        fenced = "```sql\nSELECT id FROM users;\n```"
        self.assertEqual(strip_markdown_fences(fenced), "SELECT id FROM users;")
        plain = "SELECT 1;"
        self.assertEqual(strip_markdown_fences(plain), "SELECT 1;")

    def test_prompt_and_chat_formatting(self) -> None:
        row = {
            "question": "Count users?",
            "context": "CREATE TABLE users (id INT);",
            "answer": "SELECT COUNT(*) FROM users",
        }
        prompt = build_prompt(row["question"], row["context"])
        self.assertIn("CREATE TABLE users (id INT);", prompt)
        self.assertIn("Count users?", prompt)

        formatted = format_as_chat(row)
        self.assertIn(SYSTEM_PROMPT, formatted["text"])
        self.assertIn("<|assistant|>\nSELECT COUNT(*) FROM users", formatted["text"])

    def test_compute_text_metrics(self) -> None:
        preds = ["SELECT * FROM t;", "SELECT name FROM t"]
        refs = ["select * from t", "SELECT id FROM t"]
        metrics = compute_text_metrics(preds, refs)
        self.assertAlmostEqual(metrics["exact_match"], 0.5)
        self.assertGreater(metrics["rouge_l_mean"], 0.7)


if __name__ == "__main__":
    unittest.main()
