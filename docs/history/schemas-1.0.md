# Stage hand-off schemas

The JSON/pickle contracts between Argus stages. Until WP0 Step C rewrites this page,
it is the five former per-module `CONTRACT.md` files, merged unchanged in pipeline order.
They still use the old package names: `argus_ast` = `argus.frontend`,
`argus_dfg` = `argus.graph.dfg`, `argus_cfg` = `argus.graph.fsm`,
`argus_digraph` = `argus.graph.merge_v1`, `argus_ml` = `argus.labels` / `argus.features`.

---

<!-- from modules/verilog_ast_parser/CONTRACT.md -->
# CONTRACT: AST (schema 1.0)

This module **produces** the AST artifact. It consumes only raw Verilog.

## Output

`parse_verilog(...) -> ASTArtifact`

| Field | Type | Meaning |
|---|---|---|
| `top_module` | `str` | name of the top module (after optional rename) |
| `source_files` | `tuple[str, ...]` | provenance |
| `ast` | `pyverilog.vparser.ast.Source` | the lossless AST root |

### On disk (`artifact.save(dir)`)

* `ast.pkl` - **the interchange format**. A pickled dict:
  `{"schema_version": "1.0", "kind": "ast", "top_module": str, "source_files": [str], "ast": Source}`.
  Downstream modules load it with `pickle.load` (trusted input only) and must check
  `kind == "ast"` and `schema_version == "1.0"`.
* `ast.json` - human-readable view, **not** an interchange format:
  `{"schema_version", "kind", "top_module", "source_files", "ast": {"type", "attrs", "lineno", "children": [...]}}`.

## Versioning

Any breaking change to the pickle payload bumps `schema_version` (major). Consumers
must reject unknown versions.

---

<!-- from modules/ast_to_dfg/CONTRACT.md -->
# DFG Contract (Schema 1.0)

## Input Contract

This module accepts the Argus AST artifact (`ast.pkl`). It reads the `Source` node and generates a Data Flow Graph by walking the PyVerilog dataflow structures.

## Output Contract

The DFG is emitted as `dfg.json`. It encodes a directed multi-graph tracking the data flow of the design.

### Graph Rules
* **Nodes**: Represent either signals (nets, registers, ports) or operators/constants.
* **Edges**: Directed from operand (source) to operator (destination), matching the flow of data.
* **`sequential` attribute**: True if the edge terminates into a register updated on a clock edge (non-blocking assignments).

### Node Types
* `signal`: Verilog nets/registers.
* `const`: Constants and eval values.
* `operator`: Unary and binary operations (e.g. `+`, `&`, `~`).
* `branch`: Conditionals. `COND` -> branch, `TRUE` -> branch, `FALSE` -> branch.
* `concat`: Concatenation of signals.
* `partselect`: Selecting bits from a signal.
* `pointer`: Pointer dereference into an array.
* `delay`: Delay operator.
* `syscall`: System calls like `$display`.
* `undefined`: Undefined nodes.
* `highz`: High impedance nodes.
* `unknown`: Unknown/Unsupported PyVerilog nodes.

### Schema: `dfg.json`

```json
{
  "schema_version": "1.0",
  "kind": "dfg",
  "top_module": "top",
  "nodes": [
    {
      "id": "top.clk",
      "type": "signal",
      "label": "clk",
      "termtype": ["Input"]
    },
    {
      "id": "op_1",
      "type": "operator",
      "label": "And"
    }
  ],
  "edges": [
    {
      "src": "top.clk",
      "dst": "op_1",
      "label": "0",
      "sequential": false
    },
    {
      "src": "op_1",
      "dst": "top.out",
      "label": "assign",
      "sequential": true
    }
  ]
}
```

---

<!-- from modules/ast_to_cfg/CONTRACT.md -->
# CONTRACTS: AST (input) and CFG (output), schema 1.0

## Input - AST (`ast.pkl`, produced by `argus_ast`)

A pickled dict (trusted input only):

```text
{"schema_version": "1.0", "kind": "ast", "top_module": str,
 "source_files": [str], "ast": <pyverilog.vparser.ast.Source>}
```

`build_cfg` also accepts a bare pyverilog `Source` node plus `top_module`. It rejects
any other `kind` or `schema_version`. This module re-implements the check locally; it
does **not** import `argus_ast`.

## Output - CFG document

```json
{
  "schema_version": "1.0",
  "kind": "cfg",
  "top_module": "traffic",
  "fsms": [
    {
      "signal": "traffic.state",
      "delay_cnt": 0,
      "states": ["0", "1", "2"],
      "transitions": [
        {"src": "0", "dst": "1", "condition": "(traffic_start>'d0)"},
        {"src": "1", "dst": "2", "condition": null}
      ]
    }
  ]
}
```

| Field | Rule |
|---|---|
| `fsms[].signal` | hierarchical register name, e.g. `traffic.state`. **Join key** used by the digraph module to find the same signal in the DFG |
| `fsms[].states` | state labels as strings, numerically sorted |
| `transitions[].src` | a declared state, or `"*"` meaning "from every state" |
| `transitions[].dst` | always a declared state (never an edge label) |
| `transitions[].condition` | `null` = unconditional, else a readable expression (flattened names, `.` becomes `_`) |

Designs with no detected FSM produce `"fsms": []` (valid).

`argus_cfg.validate_cfg_document(doc)` enforces all of the above; consumers should call
an equivalent check at their boundary.

## Graph view

`CFGResult.to_networkx()` -> `DiGraph`. Node id `"{signal}::state::{state}"`
(`kind="fsm_state"`); edges `kind="control_flow"` with `condition`.

## Versioning

A breaking change bumps `schema_version`'s major number; consumers must reject
versions they do not know.

---

<!-- from modules/dependency_digraph/CONTRACT.md -->
# Dependency Digraph Contract (Schema 1.0)

## Input Contract

Accepts `cfg.json` and `dfg.json` conforming to their respective 1.0 schemas. Both must correspond to the same `top_module`.

## Output Contract

Emits `digraph.json`. This merges data flow and control flow dependencies into a single networkx-compatible graph structure.

### Graph Rules
* Merges all nodes from the DFG.
* Adds `fsm_state` nodes representing FSM states.
* Adds control dependency edges (`control_dep`) connecting:
  * FSM state registers to signal assignments that occur in conditionals relying on them.
  * FSM state registers to their specific FSM states.
* Adds FSM transitions (`fsm_trans`).

### Edge Kinds
* `dataflow`: pure dataflow (inherited from DFG).
* `control_dep`: Control dependency from FSM logic.
* `fsm_trans`: State transition between FSM states.

---

<!-- from modules/argus_ml/CONTRACT.md -->
# Argus ML Contract

## Input Contract

This module accepts `digraph.json` (the Dependency Digraph) and transforms it into a PyTorch Geometric `Data` object to feed into the graph neural networks.
It does not depend on any specific parsing engine (e.g., PyVerilog or Yosys).

## Output Contract

Emits classification probabilities (Trojan likelihood) or node embeddings for hardware intellectual property analysis.
