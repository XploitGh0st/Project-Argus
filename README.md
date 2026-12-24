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
    V --> T[Text of each line<br/>names removed]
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
pip install -e ".[ml]"          # scan; no GPU and no download of a language model needed
pip install -e ".[ml,formal]"   # adds --confirm
```

## Quickstart

```bash
argus scan tests/fixtures/verilog/trojan_trigger.v
argus scan tests/fixtures/verilog/trojan_trigger.v --confirm
argus graph build tests/fixtures/verilog/trojan_trigger.v -o out/digraph.json
```

<!-- example:begin -->
<!-- example:end -->

`argus scan` takes a file or a folder and exits with 0 (no finding), 1 (suspicious) or 2 (error).
`--format json` writes a [machine-readable report](docs/schemas.md#scan-report). `--no-text` uses a model that
only sees the graph.

## Results

<!-- results:begin -->
**Interim results.** The comparison models and ablations are still in training, so the full tables and the verdicts on
the [registered hypotheses](docs/preregistration_v2.md) are not measured yet. Finished so far, mean ± standard
deviation over five seeds:

| Model | Generated, random split: design AUROC | Trust-Hub: design AUROC | Trust-Hub: Top-5% line recall | GHOST: design AUROC | GHOST: Top-5% line recall | Clean IP flagged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Constant rule, no learning | 0.957 ± 0.013 | 0.736 ± 0.000 | 0.040 ± 0.000 | 0.714 ± 0.000 | 0.079 ± 0.000 | 0.257 ± 0.034 |
| Phase 1 features, gradient boosting | 0.935 ± 0.007 | 0.668 ± 0.092 | 0.298 ± 0.037 | 0.760 ± 0.076 | 0.432 ± 0.024 | 0.146 ± 0.066 |
| Graph network without text (`model-graph.pt`) | 0.994 ± 0.003 | 0.778 ± 0.038 | 0.254 ± 0.017 | 0.683 ± 0.016 | 0.273 ± 0.019 | 0.169 ± 0.077 |
| **Argus** (`model.pt`) | 0.994 ± 0.003 | 0.718 ± 0.038 | 0.277 ± 0.016 | 0.738 ± 0.045 | 0.343 ± 0.036 | 0.163 ± 0.095 |

Argus is close to perfect on generated Trojans of the kind it was trained on, and much weaker on real benchmarks.
There it is not shown to beat the Phase 1 features at finding Trojan lines.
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
| WP3 Honest re-baseline of Phase I models | In progress: collapsed graphs measured, uncollapsed graphs not measured yet |
| WP4 Generated Trojan dataset with a quality gate | Done: 1,259 Trojans in 524 hosts; the sample audit needs a human sign-off |
| WP5 Graph v2 | Done |
| WP6 Line embeddings | Done: hashed tokens chosen on validation designs |
| WP7 Fusion GNN | In progress: main model trained and released; `fusion-hgt` and ablations in training |
| WP8 Formal confirmation stage | Done; the optional payload check is not implemented |
| WP9 Evaluation harness, paper and release | In progress: harness done, runs partly finished |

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
