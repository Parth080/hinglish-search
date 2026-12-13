import json

import pytest
from pydantic import ValidationError

from hinglish_search.gen.config import CONFIG_PATH, load_config
from hinglish_search.proxy.style import CHAT_FORMS, REFERENCE_PATH

CONFIG = load_config()


def test_the_shipped_config_loads():
    assert CONFIG.model


def test_the_reference_holds_the_numbers_in_the_decisions_log():
    families = CONFIG.style_noise.families
    assert (families["nahi"]["nhi"], families["nahi"]["nahi"]) == (504, 243)
    assert (families["hai"]["h"], families["hai"]["hai"]) == (1509, 3668)
    assert (families["kab"]["kb"], families["kab"]["kab"]) == (341, 751)
    assert (families["kare"]["kre"], families["kare"]["kare"]) == (99, 205)


def test_noise_can_produce_every_chat_form_the_style_check_measures():
    families = CONFIG.style_noise.families.values()
    for short, long in CHAT_FORMS:
        assert any(short in forms and long in forms for forms in families), (short, long)


@pytest.mark.skipif(not REFERENCE_PATH.exists(), reason="python -m hinglish_search.proxy not run")
def test_counts_match_the_built_style_reference():
    chat_forms = json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))["chat_forms"]
    table = {
        form: count
        for family in CONFIG.style_noise.families.values()
        for form, count in family.items()
    }
    for pair, counts in chat_forms.items():
        short, long = pair.split("/")
        assert (table[short], table[long]) == (counts["short"], counts["long"]), pair


def test_every_spelling_is_plain_lowercase_ascii():
    for spellings in CONFIG.style_noise.families.values():
        for form, count in spellings.items():
            assert form.isascii() and form.isalpha() and form.islower()
            assert count > 0


def test_each_family_has_a_choice_and_contains_its_own_word():
    for word, spellings in CONFIG.style_noise.families.items():
        assert len(spellings) >= 2
        assert word in spellings


def test_every_target_only_form_belongs_to_a_family():
    all_forms = {form for spellings in CONFIG.style_noise.families.values() for form in spellings}
    assert set(CONFIG.style_noise.target_only) <= all_forms


def test_the_presence_penalty_stays_off():
    # Models can ship with this on. It garbled Hindi in the bake-off.
    assert CONFIG.options["presence_penalty"] == 0


def test_an_unknown_config_key_is_rejected(tmp_path):
    # A mistyped option would otherwise be ignored, and the default would run instead.
    path = tmp_path / "generator.yaml"
    path.write_text(CONFIG_PATH.read_text(encoding="utf-8") + "\nstray_key: 1\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="stray_key"):
        load_config(path)


def test_rates_must_be_probabilities(tmp_path):
    text = CONFIG_PATH.read_text(encoding="utf-8").replace("typo_rate: 0.05", "typo_rate: 5")
    path = tmp_path / "generator.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(path)
