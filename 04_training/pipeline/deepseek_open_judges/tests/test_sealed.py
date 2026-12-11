import json

import pytest

from measure import sealed

QID = "question-0123456789abcdef01234567"


@pytest.fixture
def manifest(tmp_path, monkeypatch):
    path = tmp_path / "final_test_v2.json"
    path.write_text(
        json.dumps(
            {
                "questions_sha256": "abc",
                "question_ids": [QID],
                "prompt_sha256": {
                    QID: {
                        "chinese": sealed.text_sha256("一个 封存的\n问题？"),
                        "english": sealed.text_sha256("A sealed question?"),
                    }
                },
            }
        )
    )
    monkeypatch.setattr(sealed, "SEALED", path)
    monkeypatch.delenv("BASED_FINAL_RUN", raising=False)
    for f in (sealed.manifest, sealed.sealed_ids, sealed.sealed_hashes):
        f.cache_clear()
    yield
    for f in (sealed.manifest, sealed.sealed_ids, sealed.sealed_hashes):
        f.cache_clear()


def test_refuses_sealed_ids_and_texts(manifest):
    assert sealed.is_sealed({"id": QID})
    assert sealed.is_sealed({"question_id": f"{QID}-en"})
    assert sealed.is_sealed({"key": f"{QID}:3"})
    assert sealed.is_sealed({"id": "x", "prompt": "  一个 封存的 问题？ "})  # whitespace differs
    assert sealed.is_sealed({"messages": [{"role": "user", "content": "A sealed question?"}]})
    assert sealed.is_sealed({"prompts": {"english": "A sealed question?"}})
    assert not sealed.is_sealed({"id": "question-ffffffffffffffffffffffff", "prompt": "Other?"})
    with pytest.raises(sealed.SealedError):
        sealed.refuse([{"id": "a", "prompt": "fine"}, {"id": QID}], "test")
    sealed.refuse([{"id": "a", "prompt": "fine"}], "test")


def test_final_run_token_unseals(manifest, monkeypatch):
    sealed.refuse([{"id": QID}], "test", token="final-test-v2:abc")
    with pytest.raises(sealed.SealedError):
        sealed.refuse([{"id": QID}], "test", token="final-test-v2:wrong")
    monkeypatch.setenv("BASED_FINAL_RUN", "final-test-v2:abc")
    sealed.refuse([{"id": QID}], "test")
