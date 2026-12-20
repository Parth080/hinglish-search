import unittest
from importlib.util import find_spec

if find_spec("modal"):
    from experiments.modal_app import qwen_small_pilot, science_context_summary


@unittest.skipUnless(find_spec("modal"), "Modal client is not installed")
class ModalPilotTest(unittest.TestCase):
    def test_pilot_rejects_large_batches_before_starting_ollama(self):
        with self.assertRaisesRegex(ValueError, "1-4"):
            qwen_small_pilot.local(["question"] * 5)
        with self.assertRaisesRegex(ValueError, "1-4"):
            qwen_small_pilot.local(["x" * 501])

    def test_science_check_counts_context(self):
        rows = [{"question_hi": "A ()?", "hint_en": "hint", "choices_en": ["a", "b"]}]
        self.assertEqual(
            science_context_summary.local(rows),
            {
                "questions": 1,
                "with_hint": 1,
                "with_choices": 1,
                "with_blank": 1,
            },
        )
