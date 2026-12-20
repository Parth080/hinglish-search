import unittest
from importlib.util import find_spec

if find_spec("modal"):
    from experiments.modal_app import qwen_small_pilot


@unittest.skipUnless(find_spec("modal"), "Modal client is not installed")
class ModalPilotTest(unittest.TestCase):
    def test_pilot_rejects_large_batches_before_starting_ollama(self):
        with self.assertRaisesRegex(ValueError, "1-4"):
            qwen_small_pilot.local(["question"] * 5)
        with self.assertRaisesRegex(ValueError, "1-4"):
            qwen_small_pilot.local(["x" * 501])
