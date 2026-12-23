# Architecture

Argus is one Python package, `argus` (`src/argus/`). A scan runs these stages:

```mermaid
graph LR
    V[Verilog files] --> F[frontend<br/>parse, keep line numbers]
    F --> G[graph<br/>digraph 2.0]
    G --> X[features<br/>one row per node]
    V --> T[text<br/>one vector per line]
    X --> M[ml<br/>fusion network]
    T --> M
    G --> M
    M --> R[ranked source lines]
    R --> C[formal<br/>can the condition occur?]
```

| Package | What it does | Entry points |
| --- | --- | --- |
| `argus.frontend` | Expands includes and macros without moving a line, then parses with PyVerilog. A `LineMap` maps every line back to its file | `parse_sources` |
| `argus._pyverilog` | Patches for PyVerilog 1.3: speed, bug fixes and line numbers on data-flow nodes | applied on import |
| `argus.graph` | Data-flow graph with register, control-dependence and state-machine edges; every node has a file and a line. Constant tables (`case` with 16 or more constant entries) become one node | `build_graph`, `Digraph` |
| `argus.labels` | Exact Trojan lines from the difference between clean and infected source; the Phase 1 labels for comparison | `diff_lines`, `node_labels` |
| `argus.features` | Rarity of conditions, structure, and the 62 Phase 1 features | `node_matrix`, `legacy_matrix` |
| `argus.text` | Removes comments and names, then turns every code line into a vector: hashed tokens by default, or a code language model | `normalize_design`, `embed_designs` |
| `argus.ml` | Baselines and the fusion network (R-GCN or HGT) | `FusionModel` |
| `argus.formal` | Turns an alert into a cover property and checks it with `yosys-smtbmc`, the engine of SymbiYosys | `check_cover`, `confirm_alerts` |
| `argus.datagen` | Inserts Trojans into clean designs with a language model and checks each one | `argus dataset` |
| `argus.external` | Loads Trust-Hub, GHOST and clean third-party IP as test sets | `argus external` |
| `argus.exp` | Splits, metrics, experiment runner and reports | `argus exp` |
| `argus.detect` | The scan from files to a report | `detect` |

## Data that passes between stages

- **`Sample`** (`argus.dataset`): one design with its files, Trojan lines, base design, Trojan type and
  generator. Datasets are JSON Lines files of samples.
- **Digraph 2.0** (`argus.graph.digraph`): see [schemas](schemas.md).
- **`Prepared`** (`argus.exp.prepare`): the arrays of one sample: node features, edges, labels and which
  node sits on which line.

Stages cache their output under `.cache/` (or `$ARGUS_CACHE`), keyed by a hash of the input text and
the options, so changing one stage repeats only what depends on it.

## How a line gets its score

1. Every graph node gets its features, and every code line gets its own *line node* with the line's
   embedding. Line nodes are linked to the graph nodes on that line and to the next line, so lines
   without logic (`begin`, port lists) also get a score.
2. Three rounds of message passing run over typed edges (data, condition, register, control dependence,
   state transition, line), each also in reverse.
3. The network gives each node a probability. A line gets the highest one among its nodes.
4. A design gets the mean of its five highest line scores. The threshold comes from validation designs.

## Phase 1

The Phase 1 code path is kept for reproduction: `argus.graph.merge_v1`, `argus.graph.fsm`,
`argus.labels.wl`, `argus.features.legacy`, `scripts/v1/` and `models/v1-hgb/`. Its results are in
[Phase 1 results](results-v1.md).
