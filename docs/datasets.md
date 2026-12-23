# Datasets

Argus commits manifests, checksums and instructions. It does not redistribute benchmark designs.

| Set | Purpose | Status |
| --- | --- | --- |
| [Trust-Hub](#trust-hub) | Phase 1 training and evaluation; external test set in v2 | In use; download it yourself |
| [Generated Trojans](#generated-trojans-planned) | Training set for v2 | Does not exist yet |
| [GHOST](#ghost-planned) | External test set for v2 | Public; not integrated into Argus yet |
| [Clean real IP](#clean-real-ip-planned) | False-alarm rate on clean designs | Does not exist yet |

## Trust-Hub

RTL hardware-Trojan benchmarks from [Trust-Hub](https://trust-hub.org).
[`data/trusthub/manifest.json`](../data/trusthub/manifest.json) lists 62 benchmarks:

| Family | Benchmarks | Language | Used in Phase 1 |
| --- | ---: | --- | --- |
| AES | 27 | Verilog | 24; the graph build fails for AES-T400, AES-T1600 and AES-T1700 |
| RS232 | 14 | Verilog | 14 |
| PIC16F84 | 4 | Verilog | 4 |
| wb_conmax | 2 | Verilog | 2 |
| memctrl | 1 | Verilog | 0; no clean reference, and the graph build fails |
| MC8051 | 7 | VHDL | 0; VHDL is out of scope |
| BasicRSA | 4 | VHDL | 0; VHDL is out of scope |
| b19 | 3 | VHDL | 0; VHDL is out of scope |

### Download

1. Download the RTL Trojan benchmarks from the Trust-Hub website. The site may ask you to register.
2. Unpack them so that each benchmark is a folder directly inside one directory.
3. Put that directory at `data/trusthub/raw/`, or link to it:

   ```bash
   ln -s /path/to/trusthub data/trusthub/raw                                         # Linux, macOS
   ```

   ```powershell
   New-Item -ItemType Junction -Path data\trusthub\raw -Target C:\path\to\trusthub   # Windows
   ```

### Layout

```text
data/trusthub/
├─ README.md  manifest.json  SHA256SUMS      # committed
└─ raw/                                      # gitignored
   ├─ AES-T100/src/TjFree/*.v                # clean design
   ├─ AES-T100/src/TjIn/*.v                  # infected design
   └─ RS232-T100/src/*.v                     # some families share one clean reference
```

`clean_dir` and `infected_dir` in the manifest give the exact folders of each benchmark, relative to `raw/`.

### Verify

```bash
argus data verify data/trusthub               # or add: --root /path/to/trusthub
```

This checks the 546 files in `SHA256SUMS`. It prints `MISSING` or `MISMATCH` for each problem file and
exits with 1 if there is one. A mismatch means that your copy differs from the one behind the Phase 1
results. Do not edit the downloaded files, and never commit them.

More detail: [`data/trusthub/README.md`](../data/trusthub/README.md). What Phase 1 measured on this set:
[results-v1.md](results-v1.md).

## Generated Trojans (planned)

**This set does not exist yet.** It is work package WP4. No sample has been generated, so there are no
counts or pass rates to report, and there is no dataset card yet. The rules it must follow are:

- **Clean designs:** single-module, synthesizable Verilog from an open corpus. A design must parse with
  Argus, have 30 to 800 lines and at least one clocked `always` block, and have a testbench or be
  drivable by random input.
- **Insertion:** a language model inserts one Trojan of a given type (functional change, information leak,
  denial of service or performance degradation) with a rare trigger. Two model families are used, and
  each sample records which model made it.
- **Quality gate:** a sample is kept only if it passes every check. The reason for each rejection is
  recorded.
  - It parses with Argus and compiles with Icarus Verilog.
  - While the trigger does not fire, its outputs match the clean design over N random cycles (N starts at
    10,000).
  - A formal cover check shows that the trigger can be reached.
  - The trigger does not fire during the random cycles.
- **Leakage scrub:** comments are removed, and identifiers are renamed the same way in the clean and the
  infected version. A sample is dropped if its changed lines contain words such as `trojan`, `trigger`,
  `payload` or `malicious` before renaming.
- **Labels:** from the source difference between the clean and the infected version (WP2).
- **Split:** by clean base design, so that no host design is in both training and test data.

## GHOST (planned)

[GHOST](https://github.com/NMSU-PEARL/GHOST_benchmarks) is a public set of Trojans that language models
(GPT-4, Gemini 1.5 Pro and LLaMA 3) inserted into AES-128, SRAM and UART designs. In v2 it is an external
test set: **it must never be used for training**, model selection or threshold choice.

**It is not integrated yet.** There is no manifest or checksum file for it in this repository, and Argus
results on it are not measured yet.

- **License:** the GHOST authors' own work is BSD-3-Clause. The base designs and the files derived from
  them, which include the RTL with inserted Trojans, keep their original licenses: Apache-2.0 (AES-128),
  MIT (UART) and BSD-3-Clause (SRAM). See `THIRD_PARTY_NOTICES.md` in that repository.
- **Layout:** `<model>/<design>/worked/<ID>/` holds a finished Trojan design, and the `*HT_free` folder next
  to it holds the clean reference. Folders named `X` hold failed attempts. Each design folder also has
  testbenches and synthesized netlists (`*_net_*.v`), which are not RTL inputs for Argus.
- **Shared host with Trust-Hub:** the AES design is the same one. `round.v` and `table.v` in GHOST's
  GPT-4 `AES-HT_free` match those of Trust-Hub AES-T100, and `aes_128.v` differs only by two `` `include ``
  lines (line endings and spacing ignored). A model trained on Trust-Hub AES has therefore already seen the
  host of the GHOST AES designs. The same applies to any training corpus that contains this core
  (`tiny_aes` on OpenCores), so it must be kept out of the generated set.

## Clean real IP (planned)

**This set does not exist yet.** It is part of work package WP9. It will hold real designs without
Trojans, to measure how often Argus raises a false alarm. That rate is not measured yet.

The planned sources are [OpenCores](https://opencores.org) and
[OpenTitan](https://github.com/lowRISC/opentitan). No designs have been selected. Licenses differ between
OpenCores projects, so each one is checked and recorded when a design is selected. OpenTitan is Apache-2.0
and written mostly in SystemVerilog, while Argus parses Verilog, so its blocks need a conversion step or a
different front end first.
