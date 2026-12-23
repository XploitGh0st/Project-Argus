# Datasets

Argus commits manifests, checksums and instructions. It does not redistribute benchmark designs.

| Set | Purpose | Status |
| --- | --- | --- |
| [Trust-Hub](#trust-hub) | Phase 1 training and evaluation; external test set in v2 | In use; download it yourself |
| [Generated Trojans](#generated-trojans-planned) | Training set for v2 | Does not exist yet |
| [GHOST](#ghost) | External test set for v2 | 17 samples; fetched from a pinned commit |
| [Clean real IP](#clean-real-ip) | False-alarm rate on clean designs | 70 samples; fetched from pinned commits |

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

### Samples for v2

`argus external build --dataset trusthub` writes 52 samples: 47 infected designs and the 5 distinct clean
designs that they come from (two AES versions, RS232, PIC16F84, wb_conmax). Clean versions that differ
only in comments or white space count as one. memctrl-T100 has no clean version and is left out.

[`trojan_types.json`](../data/trusthub/trojan_types.json) gives each benchmark a Trojan type (T1 functional
change, T2 information leak, T3 denial of service, T4 performance degradation) and the reason, taken from
the benchmark's own readme. Three cases need care:

- AES-T500, AES-T1800 and AES-T1900 drain the battery. Only the readme of AES-T1900 calls this denial of
  service; all three are T3.
- RS232-T200 has no type. Its readme describes a counter without a payload.
- RS232-T600 and both wb_conmax benchmarks have two effects. The second one is in `also`.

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

## GHOST

[GHOST](https://github.com/NMSU-PEARL/GHOST_benchmarks) is a public set of Trojans that language models
(GPT-4, Gemini 1.5 Pro and LLaMA 3) inserted into AES-128, SRAM and UART designs. In v2 it is an external
test set: **it must never be used for training**, model selection or threshold choice.

```bash
argus external fetch ghost
argus external build --dataset ghost
```

- **Content:** 14 infected designs (8 by GPT-4, 5 by Gemini, 1 by LLaMA 3; 4 of type T1, 4 of T2 and 6 of
  T3) and the 3 clean hosts. The 22 failed attempts in the repository are left out.
- **License:** the GHOST authors' own work is BSD-3-Clause. The base designs and the files derived from
  them, which include the RTL with inserted Trojans, keep their original licenses: Apache-2.0 (AES-128),
  MIT (UART) and BSD-3-Clause (SRAM). See `THIRD_PARTY_NOTICES.md` in that repository.
- **Shared host with Trust-Hub:** the AES design is the same one. `round.v` and `table.v` in GHOST's
  GPT-4 `AES-HT_free` match those of Trust-Hub AES-T100, and `aes_128.v` differs only by two `` `include ``
  lines (line endings and spacing ignored). A model trained on Trust-Hub AES has therefore already seen the
  host of the GHOST AES designs. The same applies to any training corpus that contains this core
  (`tiny_aes` on OpenCores), so it must be kept out of the generated set.

Which file versions are used, and why: [`data/ghost/README.md`](../data/ghost/README.md).

## Clean real IP

70 open-source designs without a known Trojan, from 36 GitHub repositories, to measure how often Argus
raises a false alarm. That rate is not measured yet. All have a permissive license, which is recorded per
repository. Like the other test sets, it must never be used for training.

```bash
argus external fetch clean_ip
argus external build --dataset clean_ip
```

Three limits matter for any number measured on this set. Details and the selection rules are in
[`data/clean_ip/README.md`](../data/clean_ip/README.md).

- It only holds designs that Argus can analyze. Many known cores, such as picorv32 and serv, are missing
  for that reason, and so is all SystemVerilog, including OpenTitan.
- The designs are not independent: 27 of the 70 come from two repositories.
- At least 40 of the 70 also occur in the open corpus that supplies the clean training designs. Those
  training designs must be removed first:

  ```bash
  argus external overlap data/generated/samples.jsonl
  ```

## External sample files

`argus external build` writes two files per set, both gitignored, and a report to
[`results/external/build.json`](../results/external/build.json).

| File | Content |
| --- | --- |
| `data/<set>/samples.jsonl` | The designs as published |
| `data/<set>/samples_canonical.jsonl` | The same logic in the layout of the generated set: one file, no comments, macros resolved, identifiers renamed |

The canonical form matters for text models. The published Trojans often have names such as
`Trojan_Trigger`, which give them away, and a style that differs from the training set. Report results on
the canonical form, or on both. Trojan lines are carried over token by token.

Argus builds the graph of all 139 samples in both forms, and the two forms of a design have the same number
of graph nodes.
