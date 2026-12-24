"""Every Hub repo id in the engines points at the OpenVoiceOS-Model-Exports org, or is a listed exception."""
import ast
from pathlib import Path

#: graphs read from the repository of a third party
THIRD_PARTY = {"inworld": "Younicorn/voice-isolator-ONNX"}

ENGINES = Path(__file__).resolve().parent.parent / "audiosronnx" / "engines"


def _repo_ids():
    ids = {}
    for path in sorted(ENGINES.glob("*.py")):
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == "_HF_REPO":
                        ids[path.stem] = node.value.value
    return ids


def test_repo_ids_use_new_org():
    ids = _repo_ids()
    assert len(ids) == 21
    assert {engine: ids.pop(engine) for engine in THIRD_PARTY} == THIRD_PARTY
    for engine, repo_id in ids.items():
        assert repo_id.startswith("OpenVoiceOS-Model-Exports/"), (engine, repo_id)
        assert "TigreGotico/audiosronnx-" not in repo_id, (engine, repo_id)


def test_separation_repo_id():
    assert _repo_ids()["mossformer2ss"] == "OpenVoiceOS-Model-Exports/mossformer2-ss-onnx"
