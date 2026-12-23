# Project Argus

**Project Argus** is a state-of-the-art cybersecurity framework designed to analyze hardware designs (like computer chips and processors) to detect malicious tampering (Hardware Trojans) and intellectual property theft (IP Piracy).

By reading the blueprints of a hardware chip (written in Verilog), Argus translates the code into a mathematical graph. It maps out how data moves around the chip and how decisions are made, and then feeds this vast web of connections into a Graph Neural Network (AI) to spot hidden vulnerabilities.

---

## How It Works (The Big Picture)

Imagine you have a complex blueprint for a factory. It's incredibly hard to spot a hidden, malicious conveyor belt just by reading thousands of pages of text.

Project Argus solves this by automatically drawing out a map of the factory:
1. **Reading the Blueprint:** It reads the raw code of the chip.
2. **Finding the Control Rooms:** It maps out the "state machines"—the brains that decide what the chip does at any given moment.
3. **Tracing the Pipes:** It traces exactly how data flows from one component to another.
4. **Building the Map:** It merges the control rooms and the data pipes into one massive, unified map.
5. **AI Inspection:** It hands this map to an AI trained to recognize the subtle, hidden patterns of sabotage or stolen designs.

```mermaid
graph TD
    A[Raw Verilog Source Code] -->|Ingest| B(AST Parser)
    B -->|Abstract Syntax Tree| C(Control Flow Graph)
    B -->|Abstract Syntax Tree| D(Data Flow Graph)
    C -->|FSM States| E(Dependency Digraph)
    D -->|Data Pipes| E
    E -->|Unified Hardware Graph| F(Argus ML / AI Engine)
    F -->|Inference| G((Security Verdict))

    style A fill:#f9f,stroke:#333,stroke-width:2px
    style G fill:#bbf,stroke:#333,stroke-width:2px
```

---

## Status

Project Argus v2 is being built in work packages (see `CHANGELOG.md`). A full rewrite of this
README is part of WP0 Step C.

| Work package | Status |
| --- | --- |
| WP0 Open-source restructure and reproducible baseline | Done, except the deletion of old remote branches (Step D), which needs the owner |
| WP1 Source provenance | Done |
| WP2 Exact labels from source diffs | Done; the label audit needs a human sign-off |
| WP3 Honest re-baseline of Phase I models | Not started |
| WP4 Generated Trojan dataset with a quality gate | In progress: code done, full generation running |
| WP5 Graph v2 | Done |
| WP6 Line embeddings | In progress: code done; the model choice needs the generated dataset |
| WP7 Fusion GNN | In progress: code done, training needs the generated dataset |
| WP8 Formal confirmation stage | Done; the optional payload check is not implemented |
| WP9 Evaluation harness, paper and release | In progress: harness done, runs pending |

Phase 1 results (`results/v1/`) are historical and were measured with noisy labels; they are not
the performance of the current method.

---

## Technical Architecture

> **Out of date:** this section describes the Phase 1 modules. Since WP0 they are one package,
> `argus` (`src/argus/`): `argus_ast` is `argus.frontend`, `argus_cfg` is `argus.graph.fsm`,
> `argus_dfg` is `argus.graph.dfg`, `argus_digraph` is `argus.graph.merge_v1`; the GNN code of
> `argus_ml` and `argus_controller` were removed. See `docs/schemas.md`.

Project Argus has been strictly decoupled into independent, isolated micro-modules. This "Zero Cross-Dependency" architecture allows researchers to work on, test, and upgrade individual components without breaking the rest of the pipeline.

### 1. `argus_ast` (Verilog AST Parser)
**Branch:** `feature/verilog-ast-parser`
* **Purpose:** The ingestion layer. Parses IEEE 1364-2001 Verilog RTL into an Abstract Syntax Tree (AST).
* **Tech Detail:** Leverages `pyverilog` under the hood. Strips comments, identifies the top-level module dynamically, and serializes the raw PyVerilog `Source` node into an `ast.pkl` artifact. This creates a lossless contract for downstream consumers.

### 2. `argus_cfg` (Control Flow Extractor)
**Branch:** `feature/ast-to-cfg`
* **Purpose:** Identifies Finite State Machines (FSMs) and control logic.
* **Tech Detail:** Analyzes the AST for state registers and state transitions. Bypasses legacy graphical dependencies (like PyGraphviz) in favor of emitting a strict, lightweight `cfg.json` schema containing FSM states, guards, and transition conditions.

### 3. `argus_dfg` (Data Flow Extractor)
**Branch:** `feature/ast-to-dfg`
* **Purpose:** Traces data movement and logical operations.
* **Tech Detail:** Walks the PyVerilog dataflow tree for every assigned net/register. Generates a directed multi-graph tracking operand-to-operator dataflow. Emits a strict `dfg.json` schema.

### 4. `argus_digraph` (Unified Dependency Graph)
**Branch:** `feature/dependency-digraph`
* **Purpose:** Merges Data and Control flows to reveal deep dependencies.
* **Tech Detail:** Ingests `cfg.json` and `dfg.json`. Discovers logical intersections—for example, if a DFG branch condition is governed by an FSM register from the CFG, it injects a `control_dep` (control dependency) edge. Outputs a unified `digraph.json` compatible with `networkx`.

### 5. `argus_ml` (Machine Learning Engine)
**Branch:** `feature/argus-ml`
* **Purpose:** The AI brain. Detects Trojans and IP theft.
* **Tech Detail:** A custom Graph Neural Network (GNN) engine built in `PyTorch` and `PyTorch Geometric`. Replaces legacy libraries with a highly optimized `GraphEncoder` backbone. Supports both GIN/GCN convolutions and TopK/SAG pooling. Wraps the input `digraph.json` into PyTorch `Data` objects for training/inference.

### 6. `argus_controller` (Master Orchestrator)
**Branch:** `core/argus-controller`
* **Purpose:** Pipes everything together.
* **Tech Detail:** Invokes the pipeline end-to-end. Instead of writing JSONs to disk between steps, the controller passes Python dictionaries directly between modules in memory for maximum I/O performance.

---

## Quickstart & Usage

Python 3.10 or newer.

```bash
pip install -e ".[dev]"                      # add ,ml for the Phase 1 training scripts
argus scan tests/fixtures/verilog/trojan_trigger.v
argus graph build tests/fixtures/verilog/trojan_trigger.v -o out/digraph.json
pytest
```

`argus scan` scores every graph node with the Phase 1 model in `models/v1-hgb/` and exits with 1
when it flags nodes. To re-run Phase 1 on Trust-Hub (not redistributed; see
`data/trusthub/README.md`): `make reproduce-v1`.

## Contributing
Run `make setup` (installs the pre-commit hooks), then `make lint` and `make test` before opening a pull
request. CI runs the same checks on Linux, macOS and Windows.
