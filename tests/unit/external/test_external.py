"""External datasets, on small synthetic designs in temporary folders."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import pytest

from argus.dataset import Sample, read_samples
from argus.external import build, fetch
from argus.external.canonical import CANONICAL_FILE, canonical_samples
from argus.external.clean_ip import clean_ip_samples
from argus.external.clean_ip import remote_files as clean_ip_files
from argus.external.cli import add_cli
from argus.external.common import code_digest
from argus.external.ghost import ghost_samples
from argus.external.ghost import remote_files as ghost_files
from argus.external.similarity import SimilarityIndex, contaminated_bases
from argus.external.trusthub_samples import load_trojan_types, trusthub_samples
from argus.labels.diff import diff_lines

FIXTURES = Path(__file__).parents[2] / "fixtures" / "verilog" / "external"
ROOT = Path(__file__).parents[3]
COMMIT = "0123456789abcdef0123456789abcdef01234567"


def text(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


def write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="\n")


HOST = {"host.v": text("host.v"), "adder.v": text("adder.v"), "width.vh": text("width.vh")}


@pytest.fixture(autouse=True)
def private_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("ARGUS_CACHE", str(tmp_path / "cache"))


@pytest.fixture
def trusthub_dir(tmp_path: Path) -> Path:
    data = tmp_path / "trusthub"
    entries = []
    for bench, comment in (("FAKE-T100", ""), ("FAKE-T200", "// another copy\n")):
        for name, content in HOST.items():
            write(data / "raw" / bench / "clean" / name, comment + content)
            changed = text("host_modified.v") if name == "host.v" else content
            write(data / "raw" / bench / "bad" / name, changed)
        entries.append(
            {
                "id": bench,
                "family": "FAKE",
                "language": "Verilog",
                "status": "ok",
                "clean_dir": f"{bench}/clean",
                "infected_dir": f"{bench}/bad",
            }
        )
    entries.append({**entries[0], "id": "FAKE-T300", "status": "no_clean", "clean_dir": None})
    write(data / "manifest.json", json.dumps(entries))
    types = {
        "FAKE-T100": {"type": "T1", "basis": "synthetic", "also": ["T3"]},
        "FAKE-T200": {"type": None, "basis": "synthetic"},
    }
    write(data / "trojan_types.json", json.dumps({"benchmarks": types}))
    return data


@pytest.fixture
def ghost_dir(tmp_path: Path) -> Path:
    data = tmp_path / "ghost"
    deps = {"adder.v": "free/adder.v", "width.vh": "free/width.vh"}
    bad = {"host.v": "llm/bad_HT1.v", **deps}
    manifest = {
        "repository": "https://github.com/example/bench",
        "commit": COMMIT,
        "license_files": ["LICENSE"],
        "hosts": {
            "host": {"top": "host", "license": "MIT", "files": {"host.v": "free/host.v", **deps}}
        },
        "designs": [
            {
                "id": "llm/HT1",
                "host": "host",
                "generator": "llm",
                "trojan_type": "T1",
                "annotated": {"files": bad, "status": "ok"},
                "cleaned": {"files": bad, "status": "syntax_error", "reason": "broken"},
            }
        ],
        "excluded": [{"id": "llm/HT9", "reason": "failed attempt"}],
    }
    write(data / "manifest.json", json.dumps(manifest))
    for name, content in HOST.items():
        write(data / "raw" / "free" / name, content)
    write(data / "raw" / "llm" / "bad_HT1.v", text("host_modified.v"))
    write(data / "raw" / "LICENSE", "MIT\n")
    return data


@pytest.fixture
def clean_ip_dir(tmp_path: Path) -> Path:
    data = tmp_path / "clean_ip"
    manifest = {
        "repositories": {"o/r": {"commit": COMMIT, "license": "MIT", "license_files": ["LICENSE"]}},
        "designs": [{"repo": "o/r", "top": "shifter", "files": ["rtl/shifter.v"]}],
        "excluded": [],
    }
    write(data / "manifest.json", json.dumps(manifest))
    write(data / "raw" / "o__r" / "rtl" / "shifter.v", text("shifter.v"))
    return data


# ------------------------------------------------------------------------ samples
def test_trusthub_samples_share_one_clean_design(trusthub_dir):
    clean, first, second = trusthub_samples(trusthub_dir)
    assert clean.id == clean.base == first.base == second.base == "FAKE-clean-1"
    assert clean.meta["benchmarks"] == ["FAKE-T100", "FAKE-T200"]  # comments do not matter
    assert list(clean.files) == ["adder.v", "host.v", "width.vh"]  # headers last
    assert (first.trojan_type, second.trojan_type) == ("T1", None)
    assert first.meta["also"] == ["T3"]
    assert list(first.trojan_lines) == ["host.v"]
    lines = first.files["host.v"].split("\n")
    marked = [lines[n - 1].strip() for n in first.trojan_lines["host.v"]]
    assert "reg [7:0] rare_count;" in marked
    assert "acc <= ~next;" in marked
    assert "else acc <= next;" not in marked


def test_trusthub_needs_the_download(tmp_path):
    with pytest.raises(FileNotFoundError, match="docs/datasets.md"):
        trusthub_samples(tmp_path)


def test_committed_trojan_types_cover_every_verilog_benchmark():
    manifest = json.loads((ROOT / "data/trusthub/manifest.json").read_text(encoding="utf-8"))
    verilog = {e["id"] for e in manifest if e["language"] == "Verilog"}
    assert set(load_trojan_types(ROOT / "data/trusthub")) == verilog


def test_trojan_types_need_a_basis(tmp_path):
    write(tmp_path / "trojan_types.json", '{"benchmarks": {"X": {"type": "T1"}}}')
    with pytest.raises(ValueError, match="X"):
        load_trojan_types(tmp_path)


def test_ghost_samples(ghost_dir):
    clean, infected = ghost_samples(ghost_dir)
    assert clean.id == infected.base == "host-clean"
    assert infected.generator == "llm"
    assert "llm/bad_HT1.v" in infected.meta["source"]
    assert "bad" not in "".join(infected.files)  # the file name does not give it away
    assert infected.trojan_lines == diff_lines(clean.files, infected.files)
    assert infected.trojan_lines["host.v"]
    assert len(ghost_samples(ghost_dir, "cleaned")) == 1  # a broken version is left out
    with pytest.raises(ValueError, match="variant"):
        ghost_samples(ghost_dir, "other")


def test_clean_ip_samples(clean_ip_dir):
    (sample,) = clean_ip_samples(clean_ip_dir)
    assert (sample.id, sample.base, sample.family) == ("o/r/shifter", "o/r/shifter", "o/r")
    assert (sample.top, sample.is_trojan, sample.meta["license"]) == ("shifter", False, "MIT")


def test_unfetched_files_are_reported(clean_ip_dir):
    (clean_ip_dir / "raw/o__r/rtl/shifter.v").unlink()
    with pytest.raises(FileNotFoundError, match="external fetch"):
        clean_ip_samples(clean_ip_dir)


@pytest.mark.parametrize("name", ["ghost", "clean_ip"])
def test_committed_manifests_match_their_checksums(name):
    from argus.data import read_sha256sums

    data = ROOT / "data" / name
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    files = (ghost_files if name == "ghost" else clean_ip_files)(manifest)
    assert {f.path for f in files} == set(read_sha256sums(data / "SHA256SUMS"))
    for file in files:
        assert fetch.github_url(file).startswith("https://raw.githubusercontent.com/")


def test_code_digest_ignores_comments_and_include_folders():
    a = {"m.v": '`include "/home/x/inc.h"\nmodule m; // note\nendmodule\n'}
    b = {"m.v": '`include "inc.h"\r\nmodule m;\r\n\r\nendmodule'}
    assert code_digest(a) == code_digest(b)
    assert code_digest(a) != code_digest({"m.v": "module n; endmodule"})


# --------------------------------------------------------------------- canonical form
def test_canonical_samples_keep_logic_and_trojan_lines(ghost_dir):
    samples = ghost_samples(ghost_dir)
    (clean, infected), failed = canonical_samples(samples)
    assert not failed
    code = infected.files[CANONICAL_FILE]
    assert "rare_count" not in code
    assert "`" not in code  # the macro and the include are resolved
    lines = code.split("\n")
    marked = infected.trojan_lines[CANONICAL_FILE]
    assert any("8'h5c" in lines[n - 1] for n in marked)
    assert any("8'hff" in lines[n - 1] for n in marked)
    # Clean and infected share their names, so without the Trojan lines nothing is new.
    left = {line for n, line in enumerate(lines, 1) if n not in marked}
    assert left <= set(clean.files[CANONICAL_FILE].split("\n")) | {"    end", "    else"}
    assert build.check_sample(infected)["ok"]


def test_canonical_labels_leave_out_the_unchanged_part_of_a_line():
    """One changed source line becomes several canonical lines; only the new ones are Trojan."""
    clean = "module m(clk, a, q);\ninput clk, a;\noutput q;\nassign q = a;\nendmodule\n"
    bad = clean.replace("a, q)", "a, q, t)").replace("output q;", "output q;\ninput t;")
    bad = bad.replace("q = a;", "q = (a ^ t);\nwire spare = 1'b1;")
    lines = {"m.v": (1, 4, 5)}  # a review excluded the spare wire in line 6
    assert diff_lines({"m.v": clean}, {"m.v": bad})["m.v"] == (*lines["m.v"], 6)
    samples = [
        Sample("c", "ghost", "c", "c", {"m.v": clean}, "m"),
        Sample("x", "ghost", "c", "c", {"m.v": bad}, "m", is_trojan=True, trojan_lines=lines),
    ]
    (_, infected), failed = canonical_samples(samples)
    assert not failed
    code = infected.files[CANONICAL_FILE].split("\n")
    marked = [code[n - 1].strip() for n in infected.trojan_lines[CANONICAL_FILE]]
    assert len(marked) == 3  # not `module m(`, `clk,`, `a,` and `);`
    assert re.fullmatch(r"s\d+", marked[0])
    assert marked[1].startswith("input ")
    assert re.fullmatch(r"assign s\d+ = s\d+ \^ s\d+;", marked[2])
    assert any(line.endswith("= 1'h1;") for line in code)


def test_canonical_samples_report_what_they_cannot_convert():
    broken = Sample("b", "ghost", "b", "b", {"b.v": "module b; `UNKNOWN endmodule"})
    orphan = Sample("o", "ghost", "gone", "o", dict(HOST), is_trojan=True)
    converted, failed = canonical_samples([broken, orphan])
    assert converted == []
    assert "macro" in failed["b"]
    assert "gone" in failed["o"]


# ------------------------------------------------------------------------- similarity
def test_similarity_finds_renamed_copies():
    renamed = HOST["host.v"].replace("acc", "total").replace("next", "sum")
    index = SimilarityIndex({"host": HOST, "shifter": {"s.v": text("shifter.v")}})
    assert len(index) == 2
    copy = index.closest({"x.v": renamed})
    assert copy is not None
    assert (copy.id, copy.contained) == ("host", 1.0)
    assert 0 < copy.covers < 1  # the adder and the header are missing in the query
    other = index.closest({"adder.v": "module z(input q); wire [99:0] n = {q, 98'd7}; endmodule"})
    assert other is None or other.score < 0.5


def test_contaminated_bases_ignore_infected_versions():
    def sample(id_, files, trojan=False):
        return Sample(id_, "generated", id_, id_, files, is_trojan=trojan)

    external = [Sample("host", "ghost", "host", "host", HOST)]
    training = [
        sample("copy", {"a.v": HOST["host.v"]}),
        sample("copy-bad", {"a.v": HOST["host.v"]}, trojan=True),
        sample("other", {"s.v": text("shifter.v")}),
    ]
    found = contaminated_bases(training, external)
    assert set(found) == {"copy"}
    assert found["copy"].id == "ghost:host"


# ------------------------------------------------------------------------------ fetch
def remote(path: str) -> fetch.RemoteFile:
    return fetch.RemoteFile(path, "https://github.com/o/r", COMMIT, path)


def checksums(folder: Path, contents: dict[str, bytes]) -> None:
    lines = [f"{hashlib.sha256(c).hexdigest()}  {p}\n" for p, c in contents.items()]
    write(folder / "SHA256SUMS", "".join(lines))


def test_fetch_checks_and_resumes(tmp_path, monkeypatch):
    served = {"a.v": b"module a;\nendmodule\n", "d/b c.v": b"module b;\nendmodule\n"}
    checksums(tmp_path, served)
    urls: list[str] = []

    def download(url: str) -> bytes:
        urls.append(url)
        return served["a.v" if url.endswith("a.v") else "d/b c.v"]

    monkeypatch.setattr(fetch, "_download", download)
    files = [remote(p) for p in served]
    assert fetch.fetch(tmp_path, files).fetched == 2
    assert (tmp_path / "raw/d/b c.v").read_bytes() == served["d/b c.v"]
    assert f"https://raw.githubusercontent.com/o/r/{COMMIT}/d/b%20c.v" in urls
    (tmp_path / "raw/a.v").write_bytes(b"damaged")
    again = fetch.fetch(tmp_path, files)
    assert (again.present, again.fetched, again.failed) == (1, 1, [])


def test_fetch_never_writes_unexpected_content(tmp_path, monkeypatch):
    checksums(tmp_path, {"a.v": b"expected"})
    monkeypatch.setattr(fetch, "_download", lambda url: b"something else")
    result = fetch.fetch(tmp_path, [remote("a.v"), remote("unlisted.v")])
    assert len(result.failed) == 2
    assert not (tmp_path / "raw").exists()


@pytest.mark.parametrize("path", ["../x.v", "/etc/x.v", "a/../../x.v", "C:/x.v", "a\\b.v", ""])
def test_manifest_paths_stay_inside_the_folder(path):
    with pytest.raises(ValueError, match="unsafe"):
        remote(path)


def test_only_pinned_github_files():
    with pytest.raises(ValueError, match="commit"):
        fetch.github_url(fetch.RemoteFile("a", "https://github.com/o/r", "main", "a"))
    with pytest.raises(ValueError, match="GitHub"):
        fetch.github_url(fetch.RemoteFile("a", "https://example.com/o/r", COMMIT, "a"))


# -------------------------------------------------------------------------------- CLI
def run(*argv: object) -> int:
    parser = argparse.ArgumentParser()
    add_cli(parser.add_subparsers(required=True))
    args = parser.parse_args([str(a) for a in argv])
    result: int = args.func(args)
    return result


def test_cli_build_and_overlap(tmp_path, trusthub_dir, ghost_dir, clean_ip_dir, capsys):
    out = tmp_path / "report" / "build.json"
    assert run("external", "build", "--root", tmp_path, "--out", out, "--jobs", 1) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["trusthub"]["infected"] == 2
    assert report["trusthub"]["graphs_built"] == report["trusthub"]["samples"] == 3
    assert report["trusthub"]["excluded"] == {"FAKE-T300": "no clean version"}
    assert report["ghost"]["excluded"] == {"llm/HT9": "failed attempt"}
    assert report["clean_ip"]["canonical"]["not_converted"] == {}
    samples = list(read_samples(ghost_dir / "samples.jsonl"))
    assert [s.is_trojan for s in samples] == [False, True]
    capsys.readouterr()
    ghost = ghost_dir / "samples.jsonl"
    arguments = ("external", "overlap", ghost, "--external", ghost)
    assert run(*arguments) == 1  # the set overlaps with itself
    assert "host-clean\tghost:host-clean\t1.000" in capsys.readouterr().out
    assert run("external", "build", "--root", tmp_path / "nothing", "--out", out) == 2


def test_cli_fetch_from_a_clone(tmp_path, ghost_dir, monkeypatch):
    calls = []

    def from_clone(clone: Path, file: fetch.RemoteFile) -> bytes:
        calls.append(file.source)
        return b"content of " + file.source.encode()

    monkeypatch.setattr(fetch, "_from_clone", from_clone)
    data = tmp_path / "fresh"
    write(data / "manifest.json", (ghost_dir / "manifest.json").read_text(encoding="utf-8"))
    arguments = ("external", "fetch", "ghost", "--data-dir", data, "--clone", tmp_path)
    assert run(*arguments) == 2  # no SHA256SUMS yet
    assert run(*arguments, "--update-checksums") == 0
    assert run(*arguments) == 0
    assert len(calls) == 5
    assert run("external", "fetch", "clean_ip", "--clone", tmp_path) == 2
