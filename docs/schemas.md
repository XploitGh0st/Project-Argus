# File formats

Every format has a `kind` or `schema` and a version. Readers reject versions they do not know. The Phase 1
formats (AST, DFG, CFG and digraph 1.0) are described in the repository under
`docs/history/schemas-1.0.md`; `argus parse`, `argus graph dfg|fsm|merge` and
`argus graph build --schema 1.0` still write them.

## Digraph 2.0

Written by `argus graph build`, read by `argus.graph.digraph.load_digraph`.

```json
{
  "schema_version": "2.0",
  "kind": "digraph",
  "top_module": "trojan_demo",
  "files": ["trojan_trigger.v"],
  "nodes": [
    {"id": "trojan_demo.clk", "type": "signal", "label": "clk", "termtype": ["Input"],
     "file": 0, "line": 2, "module": "trojan_demo", "width": 1}
  ],
  "edges": [
    {"src": "trojan_demo.trojan_active", "dst": "br_1", "kind": "cond", "label": "COND"}
  ]
}
```

| Node field | Meaning |
| --- | --- |
| `id` | Hierarchical name of a signal, or a number for other nodes. Unique in the document |
| `type` | `signal`, `const`, `operator`, `branch`, `concat`, `partselect`, `pointer`, `lut` (a constant table) and a few rare PyVerilog node types |
| `label` | Name, value or operator |
| `file`, `line` | Index into `files` and 1-based line in that file; `null` if unknown |
| `module` | Module that contains the node |
| `width` | Bits, or `null` if unknown |

| Edge kind | From | To |
| --- | --- | --- |
| `data` | operand | the operator or signal that uses it |
| `cond` | condition | the branch it selects |
| `register` | next value | a signal assigned on a clock edge |
| `control_dep` | condition | a signal whose assignment depends on it; `label` is `direct` or `nested` |
| `control_dep_v1` | register in a condition | the Phase 1 rule, kept for comparison |
| `fsm_trans` | next-state constant | the state register; `label` is `current->next` |

Nodes and edges are sorted, so equal input gives equal bytes.

## Samples

One dataset is one JSON Lines file, one design version per line (`argus.dataset.Sample`).

| Field | Meaning |
| --- | --- |
| `id`, `dataset` | Name, and the set it belongs to: `generated`, `trusthub`, `ghost`, `clean_ip` |
| `base` | The clean design it derives from. Splits never separate designs with the same base |
| `family` | Coarse group for reports |
| `files`, `top` | File name to Verilog text; top module or `null` |
| `is_trojan`, `trojan_type` | `T1` functional change, `T2` leak, `T3` denial of service, `T4` performance |
| `trojan_lines` | File name to 1-based lines that the Trojan added or changed |
| `generator` | Who inserted the Trojan |
| `meta` | Source, license, trigger and gate results |

## Scan report

`argus scan --format json`:

```json
{
  "schema": "argus-scan/2.0",
  "verdict": "suspicious",
  "score": 0.0,
  "threshold": 0.0,
  "top_module": "top",
  "model": "models/v2/model.pt",
  "nodes": 0,
  "lines": 0,
  "alerts": [
    {"rank": 1, "file": "top.v", "line": 11, "score": 0.0, "code": "...",
     "status": "reachable_from_reset", "detail": "...", "witness": "....vcd", "conditions": []}
  ]
}
```

`verdict` is `suspicious` or `no_finding`. The last four fields of an alert appear only with `--confirm`;
[formal confirmation](formal.md) explains the statuses. The exit code is 0 for `no_finding`, 1 for
`suspicious` and 2 for an error.

## Run files

`argus exp run` writes `results/v2/runs/<split>/<fold>/<model>/seed<k>.json.gz`: the settings, the
library versions, the commit, the design threshold, and per tested design its score and line metrics.
`argus exp report` computes every table from these files. The variant separator `/` in a model name
becomes `+` in the folder name.

## Module names of Phase 1

| Phase 1 package | Now |
| --- | --- |
| `argus_ast` | `argus.frontend` |
| `argus_dfg` | `argus.graph.dfg` |
| `argus_cfg` | `argus.graph.fsm` |
| `argus_digraph` | `argus.graph.merge_v1` |
| `argus_ml` | `argus.labels.wl`, `argus.features.legacy` (the network code was removed) |
| `argus_controller` | `argus.cli`, `argus.scan` |
