# Reproduce the results

Three levels, from minutes to about a day. Commands run from the repository root. On Windows use Git Bash,
or run the commands of the `Makefile` by hand.

## 1. Tables from the committed runs (minutes)

The result of every trained model is committed under `results/v2/runs/`: one score and the line metrics per
tested design.

```bash
pip install -e ".[dev,report]"
make report
```

This rewrites `results/v2/REPORT.md`, `matrix.csv`, `matrix.json`, the figures, and the result tables in the
README and in [Results](results.md). `git diff` should be empty.

## 2. Retrain and test (hours, needs a GPU)

1. Install PyTorch for your GPU, then `pip install -e ".[ml,text,report]"`.
2. Get the test sets. Trust-Hub needs a [manual download](datasets.md#trust-hub); the rest is fetched from
   pinned commits.

   ```bash
   argus external fetch ghost
   argus external fetch clean_ip
   argus external build
   ```

3. Get the generated dataset (`data/generated/samples.jsonl`) from the authors, or build it (level 3). It
   is not in the repository because its host designs come from public repositories without a clear license
   for each file.
4. Embed the lines, then train and test. Finished runs are skipped, so an interrupted run continues.

   ```bash
   make embed
   make train
   make report
   ```

The prompted-LLM baseline needs scores from a local model server:
`argus exp llm configs/main.yaml --server http://127.0.0.1:8092 --model qwen2.5-coder-7b`. Its replies are
cached in `data/llm/`.

Without a GPU, use the notebooks in `notebooks/colab/`.

## 3. Rebuild the dataset (about two hours, needs a GPU and two local models)

```bash
argus dataset corpus --help      # choose clean hosts from the public Verilog corpus
argus dataset generate --server http://127.0.0.1:8092 --generator qwen2.5-coder-7b --count 1000
argus dataset generate --server http://127.0.0.1:8091 --generator gemma-4-e4b --count 1000
make dataset                     # gate, rename and label the cached replies
```

`llama-server` from llama.cpp works as the server; start it with `--cache-ram 0`, or its prompt cache can
fill the memory. Icarus Verilog is required, Yosys is recommended (`ARGUS_OSS_CAD_SUITE`). Replies depend
on the model file and on the server version, so a new generation gives other samples than ours.

## Other studies

| Study | Command | Output |
| --- | --- | --- |
| Phase 1 models with exact labels (E1) | `argus exp relabel` | `results/v1_relabeled/` |
| Effect of formal checks on alerts (E5) | `argus exp formal configs/main.yaml` | `results/v2/formal_alerts.json` |
| Trust-Hub triggers | `python scripts/eval/formal_trusthub.py` | `results/formal_trusthub.json` |
| Hyperparameters | `python scripts/eval/hyperparameters.py configs/main.yaml` | `results/v2/hyperparameters.json` |
| Embedding model | `python scripts/eval/embedding_choice.py --help` | `results/embedding_choice.json` |
| Trigger-to-payload distance | `python scripts/eval/hop_count.py` | `results/hop_count.json` |
| Label statistics | `python scripts/eval/label_summary.py` | `results/labels_summary.json` |
| Phase 1 as published | `make reproduce-v1` | does not match exactly, see [Phase 1 results](results-v1.md) |

## What stays different

GPU arithmetic is not bit-exact, so retrained networks differ slightly between machines. The gradient
boosting models and all tables are deterministic for fixed library versions; each run file records its
versions and commit.
