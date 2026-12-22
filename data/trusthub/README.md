# Trust-Hub benchmarks

Argus is evaluated on RTL hardware-Trojan benchmarks from [Trust-Hub](https://trust-hub.org).
**The benchmark files are not redistributed in this repository.** Only these files are
committed:

| File | What it is |
| --- | --- |
| `manifest.json` | One entry per benchmark folder: family, language, clean and infected folders, Verilog files, and a status (`ok`, `no_clean`, `excluded`). Written by `scripts/v1/inventory.py`. |
| `SHA256SUMS` | SHA-256 of every file below the `clean_dir` / `infected_dir` of each `ok` or `no_clean` entry. Written by `argus data checksums data/trusthub`. |

## Getting the files

1. Download the RTL Trojan benchmarks (AES, RS232, PIC16F84, wb_conmax and the others in
   `manifest.json`) from the Trust-Hub website. The site may ask you to register.
2. Unpack them so that each benchmark is a folder directly inside one directory, for
   example `AES-T100/`, `RS232-T100/`, `wb_conmax-T200/`.
3. Put that directory at `data/trusthub/raw/` (this path is gitignored), or link to it:

   ```bash
   ln -s /path/to/trusthub data/trusthub/raw                                   # Linux, macOS
   ```

   ```powershell
   New-Item -ItemType Junction -Path data\trusthub\raw -Target C:\path\to\trusthub   # Windows
   ```

4. Check the files:

   ```bash
   argus data verify data/trusthub                    # or: --root /path/to/trusthub
   ```

   It prints `MISSING` or `MISMATCH` for each problem file and exits with 1 if there is
   any. A mismatch means your copy differs from the one the manifest and the Phase 1
   results were built from.

## Expected layout

```text
data/trusthub/raw/
├─ AES-T100/src/TjFree/*.v    # clean design
├─ AES-T100/src/TjIn/*.v      # infected design
├─ RS232-T100/src/*.v         # some families keep the infected design in src/ and share
├─ ...                        #   one clean reference (see clean_dir in manifest.json)
```

The paths in `manifest.json` are relative to `data/trusthub/raw/` and always use `/`.

## Notes

- The Phase 1 scripts (`scripts/v1/`) read the benchmarks from `data/trusthub/raw/`.
- `manifest.json` lists every benchmark folder found, including VHDL ones (status
  `excluded`) and a design without a clean reference (status `no_clean`). Run
  `python -c "import json,collections; print(collections.Counter(b['status'] for b in json.load(open('data/trusthub/manifest.json'))))"`
  for the current counts.
- Never commit Trust-Hub files, and never modify your downloaded copy: the checksums and
  the Phase 1 results depend on it being unchanged.
