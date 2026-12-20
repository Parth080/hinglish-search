import io
import json
import tarfile

from experiments.pilot.source_quality_flags import localized_ids, needs_image


def test_image_reference_flags():
    assert needs_image("Identify the condition shown in the image.")
    assert needs_image("What is seen on the X-ray?")
    assert not needs_image("How do image sensors work?")


def test_localized_ids_uses_only_train_and_localization(tmp_path):
    path = tmp_path / "tiny.tar.gz"
    rows = [
        {"id": "1", "partition": "train", "slot_method": [{"slot": "person", "method": "localization"}]},
        {"id": "2", "partition": "train", "slot_method": [{"method": "translation"}]},
        {"id": "3", "partition": "test", "slot_method": [{"method": "localization"}]},
    ]
    data = "\n".join(json.dumps(x) for x in rows).encode()
    with tarfile.open(path, "w:gz") as tar:
        info = tarfile.TarInfo("1.1/data/hi-IN.jsonl")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    assert localized_ids(path) == {"1"}
