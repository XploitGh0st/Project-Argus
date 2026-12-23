# Generated Trojan dataset

Clean Verilog designs and versions of them with one inserted Trojan (plan WP4). It is a defensive
data set for training and testing Trojan detectors. **Only this file is in the repository.** The
designs, the model replies and the infected RTL stay on your machine.

| File | Content |
| --- | --- |
| `raw/clean.jsonl` | accepted clean designs, original names, one sample per line |
| `raw/llm_cache/<sha256>.json` | one model request and its raw reply |
| `raw/jobs-<generator>.jsonl` | insertion jobs and the replies that belong to them |
| `raw/runs.jsonl` | time and tokens of every `generate` run |
| `samples.jsonl` | the data set: scrubbed clean and infected designs (`argus.dataset.Sample`) |

## Build it

You need Icarus Verilog on `PATH`, and Yosys with SymbiYosys (on `PATH`, or an unpacked OSS CAD
Suite whose folder is in `ARGUS_OSS_CAD_SUITE`).

```bash
# 1. Clean designs, from the CSV file of shailja/Verilog_GitHub (Hugging Face).
argus dataset corpus --source Verilog_bigquery_GitHub.csv --ghost path/to/ghost-clone

# 2. Insertions, with any OpenAI-compatible server on this machine; once per model.
llama-server -m model.gguf -ngl 99 -c 32768 --parallel 4 --host 127.0.0.1 --port 8080
argus dataset generate --server http://127.0.0.1:8080 --generator my-model --count 1200

# 3. Gate, scrub and label. Needs no model: it reads the cached replies.
argus dataset build
python scripts/eval/dataset_card.py
```

`generate` and `build` can be stopped and started again; finished work is kept. The order of the
jobs is fixed, so a larger `--count` extends an earlier run.

## Rules

- `base` names the clean design. Keep all samples with the same `base` on one side of a split.
- `trojan_lines` comes from the source diff of the two scrubbed versions.
- `meta.gate` holds the measurements of the quality gate, `meta.trigger` the trigger signal.
- Counts, pass rates and known limits: `docs/dataset_card.md`.
