# GHOST benchmarks

[GHOST](https://github.com/NMSU-PEARL/GHOST_benchmarks) (arXiv:2412.02816) is a public set of
hardware Trojans that language models inserted into three open-source hosts. Argus uses it as an
external test set: **never for training, model selection or threshold choice.**

The benchmark files are not in this repository. Only these files are committed:

| File | What it is |
| --- | --- |
| `manifest.json` | Pinned commit, hosts, the 14 Trojan designs, and the 22 failed attempts that are left out |
| `SHA256SUMS` | Checksums of the 48 files that Argus uses, licenses included |

```bash
argus external fetch ghost                      # downloads into data/ghost/raw (gitignored)
argus external fetch ghost --clone /path/to/GHOST_benchmarks   # or copies from a local clone
argus external build --dataset ghost            # writes samples.jsonl and samples_canonical.jsonl
```

## Content

| Host | Top module | License | GPT-4 | Gemini 1.5 Pro | LLaMA 3 70B |
| --- | --- | --- | --- | --- | --- |
| `aes_128` | `aes_128` | Apache-2.0 | T1, T2, T3 | T2, T3 | |
| `sram` | `SRAM_32x128_1rw` | BSD-3-Clause | T1, T2, T3 | T3 | T3 |
| `uart` | `uart_rx` | MIT | T1, T2 | T1, T3 | |

T1 changes the function, T2 leaks information, T3 denies service. The type is the "Vulnerability
ID" in each design's `*_taxonomy.txt`.

## Choices

- **Two versions of each Trojan.** `annotated` is the file the language model wrote, with comments
  and names such as `trojan_counter`. `cleaned` is the authors' version without them. Argus uses
  `annotated`, because four of the 14 `cleaned` files (GPT-4 SRAM-HT100, SRAM-HT110, SRAM-HT120 and
  UART-HT100) are not valid Verilog: Icarus Verilog rejects them too. The names are removed in
  `samples_canonical.jsonl`.
- **UART is the receiver alone.** The Trojans are in `uart_rx.v`, and the authors' testbenches
  instantiate that module. `impl_top.v` cannot be elaborated with it, because it overrides
  parameters (`BIT_RATE`, `CLK_HZ`) that this `uart_rx.v` does not have.
- **Includes.** `aes_128.v` includes `round.v` and `table.v`; the manifest lists them with each AES
  design, and Argus finds them there.
- **File names.** In the samples, a modified file has the name of the host file it replaces. The
  original name says that it is infected; it is kept in `meta.source`.
- **Trojan lines** come from the source difference to the clean host (`argus.labels.diff`).
- **Left out:** testbenches, synthesized netlists and the authors' folders of failed attempts (`X/`).

The AES host is the core that Trust-Hub also uses (`tiny_aes`). The two sets are therefore not
independent for AES.
