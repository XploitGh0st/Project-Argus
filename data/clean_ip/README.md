# Clean real IP

70 real open-source designs from 36 GitHub repositories, to measure how often Argus raises a false
alarm (split S5). **Never for training, model selection or threshold choice.**

"Clean" means that no Trojan is known or documented. Nobody has proven that there is none.

The designs are not in this repository. Only these files are committed:

| File | What it is |
| --- | --- |
| `manifest.json` | Repository, pinned commit, SPDX license and its basis, and for each design the top module and files |
| `SHA256SUMS` | Checksums of the 220 files, license files included |

```bash
argus external fetch clean_ip                   # downloads into data/clean_ip/raw (gitignored)
argus external build --dataset clean_ip         # writes samples.jsonl and samples_canonical.jsonl
```

## How the designs were chosen

1. A repository has a permissive license: MIT, ISC, BSD-2-Clause, BSD-3-Clause, Apache-2.0 or the
   OpenCores notice that allows use and distribution without restriction
   (`LicenseRef-OpenCores-Permissive`). Repositories and files under the GPL or LGPL are out.
2. A design is a top module with all the files it needs. Testbenches, vendor primitives and cores
   that need another repository are out.
3. The hosts of Trust-Hub and GHOST are out, and so are other AES cores, UARTs, plain RAMs and the
   Wishbone crossbars.
4. **Argus can build its graph.** This is a real selection: many well-known cores are missing only
   because Argus cannot analyze them (see below). A false-alarm rate on this set says nothing
   about those designs.

## Limits

- **The designs are not independent.** 15 come from `ZipCPU/wb2axip` and 12 from `dawsonjon/fpu`, and
  designs of one repository share code. `family` is the repository; resample by it for a confidence
  interval.
- **Overlap with the training corpus.** At least 40 of the 70 designs also occur in
  `shailja/Verilog_GitHub`, the source of the clean training designs: 207 of its 108,972 rows have
  half or more of their token shingles in one of these designs. Only rows that define a module of the
  same name were compared, so this is a lower bound. Remove such training designs before training:
  `argus external overlap data/generated/samples.jsonl` lists them.
- **No SystemVerilog.** OpenTitan and other SystemVerilog designs are not in the set, because the
  Argus front end reads Verilog-2001 only.
- **Verilog that Argus cannot analyze yet.** Tested and left out for this reason: `picorv32`, `serv`,
  `biriscv`, `ultraembedded/riscv`, secworks `chacha`, `md5`, `poly1305` and `prince`, and most of
  `verilog-axi`, `verilog-axis` and `verilog-i2c`. Frequent causes are a declaration list with initial
  values (`reg a = 0, b;`), functions with ANSI-style arguments (`function f(input x);`), and
  `localparam` in a parameter port list. The graph build of three cores was
  stopped after more than a minute (`ultraembedded/core_enet`, `freecores/tv80`, `darklife/darkriscv`).
