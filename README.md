# Project Argus

[![CI](https://github.com/XploitGh0st/Project-Argus/actions/workflows/ci.yml/badge.svg)](https://github.com/XploitGh0st/Project-Argus/actions/workflows/ci.yml)
![Python 3.10–3.12](https://img.shields.io/badge/python-3.10%E2%80%933.12-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Argus searches Verilog RTL for hardware Trojans: small malicious circuits with a rare trigger and a harmful
payload. It ranks the source lines of a design by how suspicious they are, and can check formally whether
the condition behind an alert can ever become true.

```mermaid
graph LR
    V[Verilog] --> G[Dependency graph<br/>every node has a line]
    V --> T[Line embeddings<br/>names removed]
    G --> M[Fusion network]
    T --> M
    M --> R[Ranked lines]
    R --> F[Formal check<br/>can it trigger?]
```

- **Lines, not nodes.** Every alert is a `file:line`.
- **Names do not count.** Signal names and comments are removed before a model sees the text.
- **Evidence.** `--confirm` gives a waveform that reaches the condition, or a proof that nothing does.
- **Measured honestly.** The evaluation was [registered before training](docs/preregistration_v2.md), tests
  on unseen Trojan types, unseen generators and external benchmarks, and reports what does not work.

Argus is a research tool. A finding is a hint for a reviewer; no finding does not mean that a design is
free of Trojans.

## Install

Python 3.10 or newer. The models are in the repository, so install from a clone:

```bash
git clone https://github.com/XploitGh0st/Project-Argus.git
cd Project-Argus
pip install -e ".[ml]"          # graph-only model
pip install -e ".[ml,text]"     # full model; downloads a 3 GB code language model on first use
pip install -e ".[ml,formal]"   # adds --confirm
```

## Quickstart

```bash
argus scan tests/fixtures/verilog/trojan_trigger.v --no-text
argus scan tests/fixtures/verilog/trojan_trigger.v --no-text --confirm
argus graph build tests/fixtures/verilog/trojan_trigger.v -o out/digraph.json
```

<!-- example:begin -->
<!-- example:end -->

`argus scan` takes a file or a folder and exits with 0 (no finding), 1 (suspicious) or 2 (error).
`--format json` writes a [machine-readable report](docs/schemas.md#scan-report). Without `--no-text` it uses
the full model.

## Results

<!-- results:begin -->
<!-- results:end -->

## Limits

- Verilog-2001 only: no SystemVerilog, no VHDL, no netlists. Some legal constructs are not supported by
  the parser; see [datasets](docs/datasets.md).
- The training Trojans were written by two language models into small open-source modules. Real attacks may
  look different.
- Trust-Hub has only four host circuits with a clean version. Results on it say little about new hosts.
- The language models may have seen Trust-Hub, GHOST or their host designs in their own training data.
- The label audit and the audit of generated samples were done by an AI assistant and still need a human.

## Work packages

| Work package | Status |
| --- | --- |
| WP0 Open-source restructure and reproducible baseline | Done, except the deletion of old remote branches (Step D), which needs the owner |
| WP1 Source provenance | Done |
| WP2 Exact labels from source diffs | Done; the label audit needs a human sign-off |
| WP3 Honest re-baseline of Phase I models | In progress |
| WP4 Generated Trojan dataset with a quality gate | In progress: code done, full generation running |
| WP5 Graph v2 | Done |
| WP6 Line embeddings | In progress: code done; the model choice needs the generated dataset |
| WP7 Fusion GNN | In progress: code done, training needs the generated dataset |
| WP8 Formal confirmation stage | Done; the optional payload check is not implemented |
| WP9 Evaluation harness, paper and release | In progress: harness done, runs pending |

Phase 1 results (`results/v1/`) are historical and were measured with wrong labels; they are not the
performance of the current method ([details](docs/results-v1.md)).

## Documentation

[Architecture](docs/architecture.md) · [Results](docs/results.md) · [Reproduce](docs/reproduce.md) ·
[Datasets](docs/datasets.md) · [Formal checks](docs/formal.md) · [File formats](docs/schemas.md) ·
[Changelog](CHANGELOG.md)

## Contributing, citing, license

See [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) and [CITATION.cff](CITATION.cff). Argus is
released under the [MIT license](LICENSE). Trust-Hub and the other benchmarks are not included and have
their own terms.
