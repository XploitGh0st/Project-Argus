"""Sample format: validation, round trip, code lines and the cache helpers."""

import pytest

from argus.cache import cache_key, cached_json
from argus.dataset import Sample, code_lines, read_samples, write_samples

FILES = {"a.v": "module a; // x\n\n/* c\n c */\nendmodule"}


def sample(**kwargs):
    base = {"id": "s", "dataset": "generated", "base": "b", "family": "b", "files": FILES}
    return Sample(**{**base, **kwargs})


def test_round_trip(tmp_path):
    samples = [
        sample(),
        sample(id="t", is_trojan=True, trojan_lines={"a.v": (1, 5)}, trojan_type="T2",
               generator="g", meta={"trigger": "x"}),
    ]  # fmt: skip
    assert write_samples(tmp_path / "d" / "s.jsonl", samples) == 2
    assert list(read_samples(tmp_path / "d" / "s.jsonl")) == samples


@pytest.mark.parametrize(
    "bad",
    [
        {"trojan_lines": {"a.v": (1,)}},
        {"is_trojan": True, "trojan_lines": {"b.v": (1,)}},
        {"is_trojan": True, "trojan_lines": {"a.v": (6,)}},
        {"is_trojan": True, "trojan_type": "T9"},
    ],
)
def test_validation(bad):
    with pytest.raises(ValueError):
        sample(**bad)


def test_code_lines_skip_blank_and_comment_lines():
    assert code_lines(FILES) == [("a.v", 1), ("a.v", 5)]


def test_content_key_depends_on_text_only():
    assert sample().content_key == sample(id="other").content_key
    assert sample().content_key != sample(files={"a.v": "module b; endmodule"}).content_key


def test_cached_json(tmp_path, monkeypatch):
    monkeypatch.setenv("ARGUS_CACHE", str(tmp_path))
    calls = []
    key = cache_key({"a": "x"}, {"v": 1})
    for _ in range(2):
        assert cached_json("stage", key, lambda: calls.append(1) or {"n": 1}) == {"n": 1}
    assert calls == [1]
    assert key != cache_key({"a": "x"}, {"v": 2}) != cache_key({"ax": ""}, {"v": 2})
