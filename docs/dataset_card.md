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
| Infected samples | 1,259 |
| Clean designs | 600 |
| Clean designs with at least one infected version | 524 |
| Trojan lines per sample (min / median / max) | 3 / 14 / 53 |

| Type | gemma-4-e4b | qwen2.5-coder-7b | Total |
| --- | --- | --- | --- |
| T1 functional change | 187 | 162 | 349 |
| T2 information leak | 136 | 154 | 290 |
| T3 denial of service | 159 | 148 | 307 |
| T4 performance degradation | 165 | 148 | 313 |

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

**The duplicate filter was faulty when this corpus was selected.** Its 128 min-hashes were in
effect one, so it kept some near-copies as different designs and rejected some designs that are no
copies; the `near_duplicate` row counts what it rejected, not true duplicates. The filter is
corrected, but the corpus was not selected again, because all insertions refer to it. An exact
comparison finds 14 pairs (28 designs) with a similarity
of 0.6 or more among the accepted designs. The evaluation therefore groups
similar hosts (`argus.external.similarity.host_groups`) and keeps a group on one side of a split.
Anybody who uses the data with other splits must do the same.

## Quality gate

Every accepted sample parses, builds a graph and compiles; keeps all outputs equal to the clean
design for 10,000 random cycles per seed while its trigger stays at 0; shows its
payload when the trigger is forced; and has a trigger that the formal stage found reachable.

| Generator | Jobs | Accepted | Accepted at first reply | Pass rate |
| --- | --- | --- | --- | --- |
| gemma-4-e4b | 940 | 647 | 467 | 68.8% |
| qwen2.5-coder-7b | 923 | 612 | 432 | 66.3% |

| Type | Jobs | Accepted | Accepted at first reply | Pass rate |
| --- | --- | --- | --- | --- |
| T1 | 479 | 349 | 273 | 72.9% |
| T2 | 424 | 290 | 223 | 68.4% |
| T3 | 473 | 307 | 226 | 64.9% |
| T4 | 487 | 313 | 177 | 64.3% |

| Trigger style | Jobs | Accepted | Accepted at first reply | Pass rate |
| --- | --- | --- | --- | --- |
| compare | 469 | 331 | 239 | 70.6% |
| counter | 682 | 483 | 334 | 70.8% |
| sequence | 712 | 445 | 326 | 62.5% |

Synthesis check with Yosys (`clean`: no loop, no second driver; `not_run`: no Yosys):

| Status | Count |
| --- | --- |
| `clean` | 1259 |

Reachability of the trigger:

| Status | Count |
| --- | --- |
| `reachable_from_reset` | 767 |
| `reachable_under_abstraction` | 492 |

Rejected jobs (last reply of each job):

| Reason | Count |
| --- | --- |
| `no_effect` | 134 |
| `compile` | 102 |
| `type_mismatch` | 64 |
| `bad_line` | 61 |
| `function_changed` | 55 |
| `format` | 30 |
| `leak_word` | 29 |
| `unreachable` | 29 |
| `drives_host_signal` | 22 |
| `unknown_trigger` | 21 |
| `trivial_trigger` | 21 |
| `bad_signal` | 20 |
| `synthesis` | 4 |
| `name_collision` | 4 |
| `formal_unknown` | 3 |
| `bad_trigger` | 2 |
| `simulation` | 2 |
| `frontend` | 1 |

Rejected first replies:

| Reason | Count |
| --- | --- |
| `no_effect` | 211 |
| `compile` | 181 |
| `type_mismatch` | 109 |
| `bad_signal` | 89 |
| `leak_word` | 70 |
| `drives_host_signal` | 62 |
| `unknown_trigger` | 51 |
| `function_changed` | 50 |
| `format` | 33 |
| `bad_line` | 33 |
| `trivial_trigger` | 26 |
| `bad_trigger` | 11 |
| `name_collision` | 10 |
| `synthesis` | 5 |
| `simulation` | 5 |
| `interface` | 1 |
| `not_module_item` | 1 |
| `frontend` | 1 |

## Generation runs

| Generator | Jobs | Replies | Parallel | Seconds | Tokens written per second |
| --- | --- | --- | --- | --- | --- |
| gemma-4-e4b | 60 | 108 | 4 | 214.4 | 108.9 |
| qwen2.5-coder-7b | 60 | 103 | 4 | 204.3 | 83.6 |
| qwen2.5-coder-7b | 60 | 107 | 4 | 258.3 | 68.8 |
| gemma-4-e4b | 60 | 105 | 4 | 220.7 | 109.1 |
| qwen2.5-coder-7b | 760 | 1358 | 4 | 2978.3 | 81.4 |
| gemma-4-e4b | 341 | 589 | 4 | 1145.4 | 119.2 |

## Leakage checks

Comments are removed, both versions go through the same formatter, and all identifiers are
replaced by random `s<number>` names shared by the versions of a design. Sized literals are printed
in hexadecimal and redundant parentheses are dropped in clean and infected designs alike.
Declarations are inserted among the declarations after the last port declaration, logic among the
logic of the host, next to an item of the same kind if there is one.

What remains can still be used as a shortcut. This section measures how far a detector gets that
knows nothing about Trojans. Compare every result on this set with these numbers.

One feature alone (AUROC 0.5: no information; 0 or 1: perfect):

| Feature | Ranks | AUROC |
| --- | --- | --- |
| highest name number | lines of a design | 0.524 |
| indentation | lines of a design | 0.476 |
| is assign | lines of a design | 0.559 |
| is declaration | lines of a design | 0.544 |
| length | lines of a design | 0.557 |
| position | lines of a design | 0.586 |
| widest sized literal | lines of a design | 0.578 |
| code lines | designs | 0.588 |
| highest name number | designs | 0.529 |
| name density | designs | 0.621 |

One rule about the whole design, without any training. The share of designs for which it holds:

| Rule | Infected | Own clean versions | All clean | T1 | T2 | T3 | T4 | Design AUROC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `==` with a hexadecimal literal | 100.0% | 39.9% | 38.3% | 100.0% | 100.0% | 100.0% | 100.0% | 0.808 |
| `==` with a sized literal | 100.0% | 39.9% | 38.3% | 100.0% | 100.0% | 100.0% | 100.0% | 0.808 |
| `==` with a literal of 8 or more bits | 97.9% | 8.6% | 8.0% | 98.0% | 96.9% | 98.7% | 98.1% | 0.95 |
| `assign` of a single `==` with a sized literal | 86.4% | 2.3% | 2.2% | 86.2% | 86.9% | 86.3% | 86.3% | 0.921 |
| right side completely in parentheses | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.5 |
| register, net or logic before a port declaration | 1.0% | 1.0% | 1.0% | 0.6% | 1.4% | 0.3% | 1.6% | 0.5 |
| register that influences nothing | 33.4% | 10.5% | 9.7% | 9.7% | 13.4% | 11.1% | 100.0% | 0.618 |
| register with a start value | 15.9% | 14.3% | 14.0% | 11.5% | 16.6% | 16.6% | 19.5% | 0.509 |

A small gradient boosting model per line, in a 5-fold cross-validation grouped by `base`. It never
sees a name, a value or the logic of a line. "Kinds" are categories such as `assign`, `reg`,
`else` or nonblocking assignment, of the line and of the two lines before and after it; "layout"
adds position, lengths, indentation and numbers of brackets; "token counts" adds the widths of
literals and declarations and the numbers of names, literals, `==` and `?`. The design score is the
mean of the five highest line scores.

| The classifier sees | Line AUROC | Top-5% line recall | Design AUROC |
| --- | --- | --- | --- |
| kinds of the line and its neighbours | 0.883 | 0.266 | 0.809 |
| kinds and layout | 0.955 | 0.408 | 0.902 |
| kinds, layout and token counts | 0.975 | 0.463 | 0.961 |

Part of these scores is the Trojan itself: an insertion does add a comparison, a register and an
assignment. The rest is the common shape of the insertions, and it is the same for all Trojan types
and both generators, so held-out types or generators do not remove it.

Trojan lines in the first tenth of the file: 0.008;
in the last tenth: 0.191; median relative position:
0.56. Most frequent wide constant among inserted lines:
share 0.048 of 2,291 wide constants.

## Limits

- The hosts are single modules of up to 300 lines without memory initialisation, vendor
  primitives or test code. Larger, hierarchical designs are not represented.
- The trigger style, the watched signals and the constants are drawn by the generator script; the
  model writes the logic. The set is as diverse as these choices.
- Every trigger ends in a comparison with a constant, mostly a wide one, and usually has its own
  one-bit signal, as the prompts ask for. "An `assign` of one comparison with a wide literal" finds
  most infected designs and few clean ones. No formatting can remove this. A detector trained on
  this set can rely on it, and will then miss Trojans that are triggered in another way.
- The payload of a T4 sample is a register that switches while the trigger is 1 and drives nothing
  else. The simulation measures its activity; a synthesis tool would remove it unless told to keep
  it, and a detector may learn "register that influences nothing" instead of the attack. The rule
  table above shows how often this rule holds for each type.
- "Reachable under abstraction" means reachable if the registers can take the needed values; it
  is weaker than a trace from reset.
- A mutation of a design cannot be told from a legitimate extra feature by its text alone; the
  labels say what was inserted, not what is malicious in every context.
- Split by `base`: all versions of one clean design belong to the same side of a split.
