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

```console
$ argus scan tests/fixtures/verilog/trojan_trigger.v --top-k 3 --confirm
top module : trojan_demo (8 lines, 14 nodes)
verdict    : suspicious (score 0.6915, threshold 0.5716)

Most suspicious lines:
  1. 1.0000  trojan_trigger.v:4  [unknown]
       wire trojan_active;
  2. 1.0000  trojan_trigger.v:11  [reachable_under_abstraction]
       assign trojan_active = (trigger_cnt == 16'hBEEF);
  3. 1.0000  trojan_trigger.v:12  [reachable_under_abstraction]
       assign out = trojan_active ? ~data : data;

A ranking is a hint for a reviewer, not proof of a Trojan or of its absence.
```

<!-- example:end -->

`argus scan` takes a file or a folder and exits with 0 (no finding), 1 (suspicious) or 2 (error).
`--format json` writes a [machine-readable report](docs/schemas.md#scan-report). `--no-text` uses a model that
only sees the graph.

## Results

All main models and the ablations are finished, with five seeds each. The baseline with a prompted language model and
the effect of the formal stage are not measured yet, so H4 is open. H3 is supported by the registered rule, but the effect
of rarity is very small. On generated Trojans the networks are
close to the upper limit, but a hand-written rule already detects most infected designs there. The external tests, S4 and S5, are the ones that
matter, and Argus does not clearly beat the simpler models on them.

<!-- results:begin -->

| Model | S1 AUROC | S1 Accuracy | S1 Top-5% recall | S2 AUROC | S2 Top-5% recall | S3 AUROC | S3 Top-5% recall | S4-trusthub AUROC | S4-trusthub Top-5% recall | S4-ghost AUROC | S4-ghost Top-5% recall | S5 FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random ranking (chance level) | 0.568 ± 0.021 | 0.673 ± 0.019 | 0.057 ± 0.006 | 0.573 ± 0.019 | 0.058 ± 0.004 | 0.578 ± 0.030 | 0.058 ± 0.004 | 0.406 ± 0.063 | 0.045 ± 0.006 | 0.462 ± 0.111 | 0.050 ± 0.031 | 0.991 ± 0.013 |
| Hand-written rule: comparison with a wide constant | 0.957 ± 0.013 | 0.944 ± 0.012 | 0.196 ± 0.005 | 0.957 ± 0.013 | 0.196 ± 0.005 | 0.957 ± 0.013 | 0.196 ± 0.005 | 0.736 ± 0.000 | 0.040 ± 0.000 | 0.714 ± 0.000 | 0.079 ± 0.000 | 0.257 ± 0.034 |
| FANCI-style rarity ranking | 0.875 ± 0.017 | 0.869 ± 0.029 | 0.281 ± 0.009 | 0.875 ± 0.018 | 0.282 ± 0.009 | 0.875 ± 0.018 | 0.281 ± 0.009 | 0.740 ± 0.000 | 0.267 ± 0.000 | 0.631 ± 0.000 | 0.199 ± 0.000 | 0.703 ± 0.108 |
| HGB, 62 Phase 1 features (Phase 1 M1, exact labels) | 0.935 ± 0.007 | 0.845 ± 0.035 | 0.415 ± 0.015 | 0.927 ± 0.008 | 0.405 ± 0.010 | 0.934 ± 0.008 | 0.409 ± 0.014 | 0.668 ± 0.092 | 0.298 ± 0.037 | 0.760 ± 0.076 | 0.432 ± 0.024 | 0.146 ± 0.066 |
| R-GCN, 62 Phase 1 features and edges (after Phase 1 M3, exact labels) | 0.995 ± 0.003 | 0.982 ± 0.008 | 0.525 ± 0.011 | 0.996 ± 0.002 | 0.519 ± 0.004 | 0.995 ± 0.003 | 0.523 ± 0.011 | 0.734 ± 0.040 | 0.179 ± 0.009 | 0.771 ± 0.013 | 0.252 ± 0.050 | 0.189 ± 0.106 |
| HGB, v2 graph features | 0.977 ± 0.004 | 0.906 ± 0.005 | 0.493 ± 0.010 | 0.956 ± 0.008 | 0.459 ± 0.009 | 0.974 ± 0.003 | 0.489 ± 0.008 | 0.758 ± 0.108 | 0.326 ± 0.056 | 0.743 ± 0.052 | 0.309 ± 0.039 | 0.226 ± 0.063 |
| Text only: HGB on line embeddings | 0.960 ± 0.015 | 0.890 ± 0.022 | 0.470 ± 0.004 | 0.947 ± 0.017 | 0.442 ± 0.009 | 0.953 ± 0.015 | 0.456 ± 0.010 | 0.581 ± 0.035 | 0.263 ± 0.018 | 0.712 ± 0.063 | 0.353 ± 0.018 | 0.554 ± 0.063 |
| Text only: network over the line chain | 0.972 ± 0.009 | 0.913 ± 0.030 | 0.489 ± 0.007 | 0.961 ± 0.015 | 0.469 ± 0.004 | 0.963 ± 0.018 | 0.477 ± 0.006 | 0.587 ± 0.008 | 0.175 ± 0.022 | 0.643 ± 0.053 | 0.250 ± 0.045 | 0.489 ± 0.066 |
| Graph only: R-GCN, v2 graph | 0.994 ± 0.003 | 0.977 ± 0.013 | 0.526 ± 0.013 | 0.994 ± 0.003 | 0.525 ± 0.008 | 0.994 ± 0.002 | 0.525 ± 0.012 | 0.778 ± 0.038 | 0.254 ± 0.017 | 0.683 ± 0.016 | 0.273 ± 0.019 | 0.169 ± 0.077 |
| HGB on line embeddings and v2 graph features | 0.991 ± 0.003 | 0.952 ± 0.011 | 0.522 ± 0.012 | 0.989 ± 0.004 | 0.512 ± 0.005 | 0.993 ± 0.002 | 0.518 ± 0.010 | 0.765 ± 0.081 | 0.352 ± 0.019 | 0.800 ± 0.036 | 0.359 ± 0.019 | 0.283 ± 0.048 |
| Argus fusion R-GCN | 0.994 ± 0.003 | 0.980 ± 0.007 | 0.527 ± 0.013 | 0.993 ± 0.003 | 0.525 ± 0.008 | 0.995 ± 0.003 | 0.524 ± 0.010 | 0.718 ± 0.038 | 0.277 ± 0.016 | 0.738 ± 0.045 | 0.343 ± 0.036 | 0.163 ± 0.095 |
| Argus fusion HGT | 0.995 ± 0.005 | 0.981 ± 0.010 | 0.526 ± 0.012 | 0.995 ± 0.002 | 0.526 ± 0.008 | 0.995 ± 0.003 | 0.526 ± 0.009 | 0.791 ± 0.041 | 0.340 ± 0.014 | 0.748 ± 0.049 | 0.393 ± 0.035 | 0.086 ± 0.030 |
| Upper limit: the true Trojan lines first | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.529 ± 0.013 | 1.000 ± 0.000 | 0.529 ± 0.009 | 1.000 ± 0.000 | 0.529 ± 0.012 | 1.000 ± 0.000 | 0.761 ± 0.000 | 1.000 ± 0.000 | 0.649 ± 0.000 | 0.000 ± 0.000 |

S5 has clean designs only: its false-positive rate is the share flagged at the threshold chosen on validation designs. Top-5% recall is the primary metric.

![Localization on all test sets](results/v2/figures/localization.svg)

**Pre-registered hypotheses**

| ID | Claim | Measured (Top-5% recall unless stated) | Verdict |
| --- | ---: | ---: | ---: |
| H1 | Fusion localizes better than text only and graph only | S2: +0.056 [+0.044, +0.069] vs. `text-net`, +0.000 [-0.003, +0.003] vs. `graph-rgcn`; S3: +0.048 [+0.037, +0.058] vs. `text-net`, -0.001 [-0.004, +0.001] vs. `graph-rgcn`; S4 Trust-Hub: +0.102 [+0.075, +0.199] vs. `text-net`, +0.023 [-0.015, +0.039] vs. `graph-rgcn` | Not supported |
| H2 | v2 control-dependence edges help | S2: +0.002 [-0.000, +0.004] vs. `fusion-rgcn/no-cdep` | Not supported |
| H3 | Rarity v2 helps | S2: +0.003 [+0.000, +0.005] vs. `fusion-rgcn/no-rarity` | Supported |
| H4 | Formal checks remove false alerts and keep true triggers (top 10) | not measured yet | not measured yet |
| H5 | A random split overstates performance | S1 0.527, S2 0.525, S3 0.524, S4 Trust-Hub 0.277 | Supported |
| H6 | Argus beats the retrained Phase 1 model | S3: +0.115 [+0.094, +0.135] vs. `hgb-62`; S4 Trust-Hub: -0.021 [-0.042, +0.028] vs. `hgb-62` | Supported only on S3 |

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
| WP7 Fusion GNN | Done: main model released, `fusion-hgt` and all ablations trained |
| WP8 Formal confirmation stage | Done; the optional payload check is not implemented |
| WP9 Evaluation harness, paper and release | In progress: harness, main models and ablations done; language-model baseline and formal stage not measured yet |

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
