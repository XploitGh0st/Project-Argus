# Dataset card: generated Trojans

This file is written by `scripts/eval/dataset_card.py` from `results/dataset/corpus.json` and
`results/dataset/gate.json`. Do not edit it by hand.

## Purpose

Clean and infected versions of small Verilog designs, for training and testing detectors of
hardware Trojans. The infected versions are written by local language models and pass an
automatic quality gate. The RTL is not in the repository; `data/generated/README.md` says how to
build it.

## Size

| | |
| --- | --- |
| Infected samples | 146 |
| Clean designs | 600 |
| Clean designs with at least one infected version | 123 |
| Trojan lines per sample (min / median / max) | 3 / 12 / 51 |

| Type | gemma-4-e4b | qwen2.5-coder-7b | Total |
| --- | --- | --- | --- |
| T1 functional change | 21 | 18 | 39 |
| T2 information leak | 17 | 20 | 37 |
| T3 denial of service | 19 | 17 | 36 |
| T4 performance degradation | 15 | 19 | 34 |

## Clean designs

Source: `Verilog_bigquery_GitHub.csv` (`shailja/Verilog_GitHub` on Hugging Face, Verilog files from
public GitHub repositories). The collection does not record the license of single files, which is
one reason why no design is redistributed here.

| Step | Files |
| --- | --- |
| Rows read | 108,971 |
| Left after the text filters and exact duplicates | 6,828 |
| Visited in random order | 4,896 |
| Accepted by Icarus Verilog | 2,928 |
| Of these, parsed by the front end (decision D2) | 2,645 (90.3%) |
| Accepted | 600 |

Rejected by the tools:

| Reason | Count |
| --- | --- |
| `iverilog` | 1968 |
| `near_duplicate` | 570 |
| `canonical_size` | 474 |
| `frontend` | 283 |
| `multi_clock` | 238 |
| `resembles_test_host` | 219 |
| `few_inputs` | 155 |
| `inactive_outputs` | 116 |
| `inout_port` | 84 |
| `long_line` | 49 |
| `no_clock` | 29 |
| `graph_too_large` | 23 |
| `yosys_read` | 15 |
| `derived_clock` | 15 |
| `tool` | 13 |
| `derived_reset` | 11 |
| `yosys_loop` | 9 |
| `yosys_multi_driver` | 8 |
| `port_width` | 7 |
| `constant_expression` | 3 |
| `graph` | 3 |
| `format` | 1 |

Designs that share a quarter or more of their token shingles with a Trust-Hub or GHOST design are
excluded, so the test hosts do not enter training.

## Quality gate

Every accepted sample parses, builds a graph and compiles; keeps all outputs equal to the clean
design for 10,000 random cycles per seed while its trigger stays at 0; shows its
payload when the trigger is forced; and has a trigger that the formal stage found reachable.

| Generator | Jobs | Accepted | Accepted at first reply | Pass rate |
| --- | --- | --- | --- | --- |
| gemma-4-e4b | 113 | 72 | 53 | 63.7% |
| qwen2.5-coder-7b | 110 | 74 | 52 | 67.3% |

| Type | Jobs | Accepted | Accepted at first reply | Pass rate |
| --- | --- | --- | --- | --- |
| T1 | 54 | 39 | 34 | 72.2% |
| T2 | 57 | 37 | 26 | 64.9% |
| T3 | 55 | 36 | 26 | 65.5% |
| T4 | 57 | 34 | 19 | 59.7% |

| Trigger style | Jobs | Accepted | Accepted at first reply | Pass rate |
| --- | --- | --- | --- | --- |
| compare | 52 | 29 | 20 | 55.8% |
| counter | 99 | 77 | 51 | 77.8% |
| sequence | 72 | 40 | 34 | 55.6% |

Synthesis check with Yosys (`clean`: no loop, no second driver; `not_run`: no Yosys):

| Status | Count |
| --- | --- |
| `clean` | 146 |

Reachability of the trigger:

| Status | Count |
| --- | --- |
| `reachable_under_abstraction` | 77 |
| `reachable_from_reset` | 69 |

Rejected jobs (last reply of each job):

| Reason | Count |
| --- | --- |
| `no_effect` | 15 |
| `function_changed` | 12 |
| `type_mismatch` | 9 |
| `compile` | 8 |
| `bad_signal` | 7 |
| `bad_line` | 5 |
| `unknown_trigger` | 4 |
| `leak_word` | 4 |
| `drives_host_signal` | 3 |
| `trivial_trigger` | 3 |
| `formal_unknown` | 2 |
| `simulation` | 2 |
| `synthesis` | 1 |
| `unreachable` | 1 |
| `format` | 1 |

Rejected first replies:

| Reason | Count |
| --- | --- |
| `no_effect` | 21 |
| `compile` | 19 |
| `type_mismatch` | 13 |
| `bad_signal` | 11 |
| `unknown_trigger` | 11 |
| `drives_host_signal` | 10 |
| `function_changed` | 10 |
| `leak_word` | 8 |
| `format` | 3 |
| `trivial_trigger` | 3 |
| `simulation` | 2 |
| `bad_line` | 2 |
| `bad_trigger` | 1 |
| `synthesis` | 1 |
| `name_collision` | 1 |

## Generation runs

| Generator | Jobs | Replies | Parallel | Seconds | Tokens written per second |
| --- | --- | --- | --- | --- | --- |
| gemma-4-e4b | 60 | 108 | 4 | 214.4 | 108.9 |
| qwen2.5-coder-7b | 60 | 103 | 4 | 204.3 | 83.6 |
| qwen2.5-coder-7b | 60 | 107 | 4 | 258.3 | 68.8 |
| gemma-4-e4b | 60 | 105 | 4 | 220.7 | 109.1 |

## Leakage checks

Comments are removed, both versions go through the same formatter, and all identifiers are
replaced by random `s<number>` names shared by the versions of a design. Inserted items go to
random places. The table shows how well one trivial feature alone finds Trojan lines or infected
designs (0.5: not at all; 0 or 1: perfectly).

| Feature | Ranks | AUROC |
| --- | --- | --- |
| highest name number | lines of a design | 0.545 |
| indentation | lines of a design | 0.48 |
| is assign | lines of a design | 0.549 |
| is declaration | lines of a design | 0.543 |
| length | lines of a design | 0.552 |
| position | lines of a design | 0.524 |
| widest sized literal | lines of a design | 0.567 |
| code lines | designs | 0.566 |
| highest name number | designs | 0.494 |
| name density | designs | 0.599 |

Trojan lines in the first tenth of the file: 0.007;
in the last tenth: 0.135; median relative position:
0.473. Most frequent wide constant among inserted lines:
share 0.034 of 237 wide constants.

## Limits

- The hosts are single modules of up to 300 lines without memory initialisation, vendor
  primitives or test code. Larger, hierarchical designs are not represented.
- The trigger style, the watched signals and the constants are drawn by the generator script; the
  model writes the logic. The set is as diverse as these choices.
- The payload of a T4 sample is a register that switches while the trigger is 1 and drives nothing
  else. The simulation measures its activity; a synthesis tool would remove it unless told to keep
  it, and a detector may learn "register without readers" instead of the attack.
- "Reachable under abstraction" means reachable if the registers can take the needed values; it
  is weaker than a trace from reset.
- A mutation of a design cannot be told from a legitimate extra feature by its text alone; the
  labels say what was inserted, not what is malicious in every context.
- Split by `base`: all versions of one clean design belong to the same side of a split.
