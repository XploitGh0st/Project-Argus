"""The prompted-LLM baseline with a fake client."""

import json
from types import SimpleNamespace

from argus.dataset import Sample
from argus.exp.llm_baseline import WINDOW_LINES, parse_answer, prompt_windows, score_samples


def test_parse_answer():
    text = "3: 90\nLine 5: 40\n- 7 = 150\n99: 10\nThe rest looks fine: 5\n3: 20"
    assert parse_answer(text, 10) == {3: 0.9, 5: 0.4, 7: 1.0}
    assert parse_answer("NONE", 10) == {}


def test_windows_cover_every_line_with_overlap():
    lines = [f"assign s{i} = s{i + 1};" for i in range(2 * WINDOW_LINES)]
    windows = list(prompt_windows(lines))
    assert windows[0][0] == 0 and windows[1][0] < WINDOW_LINES
    last, messages = windows[-1]
    assert lines[-1] in messages[1]["content"]
    assert last + WINDOW_LINES >= len(lines)
    assert len(list(prompt_windows(lines[:5]))) == 1


def test_scores_map_back_to_source_lines_and_hide_names(tmp_path):
    source = "module evil_trojan(input a, output b);\n\n// trigger\nassign b = a;\nendmodule\n"
    sample = Sample(id="x", dataset="d", base="b", family="f", files={"m.v": source},
                    is_trojan=False)  # fmt: skip
    seen = []

    def chat(messages, params, seed):
        seen.append(messages[1]["content"])
        return SimpleNamespace(text="2: 80")

    result = score_samples([sample], SimpleNamespace(chat=chat), tmp_path / "s.json", workers=1)
    assert result == {"x": {"m.v:4": 0.8}}  # the second code line is line 4 of the file
    assert json.loads((tmp_path / "s.json").read_text()) == result
    assert "evil" not in seen[0] and "trigger\n" not in seen[0]
