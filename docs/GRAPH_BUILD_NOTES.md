# Graph Build & Elaboration Disclosures

## 1. AES Circuit Elaboration & S-Box / Table Handling
- **Full Structural Elaboration**: No modules, S-boxes, or ROMs were black-boxed or collapsed. Every S-box lookup in `table.v` (instantiated across all 10 cipher rounds as `S4_0.S_0` through `S4_0.S_3`) was elaborated into full AST, DFG, and CFG subgraphs.
- **Flat Case Statement Patch**: Standard Pyverilog evaluates case statements recursively by creating a new `FrameTable` branch per case item. For the 256-entry S-box switch in `table.v`, this caused exponential frame copies ($O(2^{256})$) and stack exhaustion. A runtime patch in [`patch_pyverilog.py`](file:///D:/Argus/Project-Argus/modules/verilog_ast_parser/src/argus_ast/patch_pyverilog.py) flattens case statements with $>32$ items, visiting each case branch sequentially.
- **Graph Scale**: Because all 40 S-box instances (4 per round $\times$ 10 rounds) are fully elaborated with individual operator and constant nodes, each AES digraph comprises $\sim 368,000$ nodes and $\sim 553,000$ edges.
- **Hierarchical Scoping**: In clean AES, the top-level module is `aes_128`. In infected AES (T100–T2100), the top file wraps `aes_128` as instance `top.AES` alongside trojan helper modules (`top.Trojan`, `top.TSC`, `top.lfsr`).

## 2. Excluded Benchmarks (4 of 48 Verilog Designs)
Four Verilog infected benchmarks could not be processed into dependency digraphs and are formally excluded:
1. `AES-T400`: Pyverilog `BindVisitor` raises `Bind dest is empty` during DFG binding of elaborated instances.
2. `AES-T1600`: Pyverilog `BindVisitor` raises `Bind dest is empty`.
3. `AES-T1700`: Pyverilog `BindVisitor` raises `Bind dest is empty`.
4. `memctrl-T100`: Pyverilog DFG evaluation fails with `Can not infer the value from non DFEvalValue object` on complex memory controller macros, and Trust-Hub provides no `TjFree` clean reference baseline.
All other 44 Verilog benchmarks parsed, synthesized to DFG/CFG, and merged successfully without error.
