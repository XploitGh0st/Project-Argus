# Project Argus

Argus searches Verilog RTL for hardware Trojans, ranks the source lines of a design by how suspicious they
are, and can check formally whether the condition behind an alert can ever become true.

```bash
pip install -e ".[ml]"
argus scan tests/fixtures/verilog/trojan_trigger.v --no-text
```

- [Architecture](architecture.md): the stages of a scan and the packages behind them
- [Results](results.md): what works, what does not, and how sure we are
- [Reproduce](reproduce.md): from a clean clone to every table
- [Datasets](datasets.md) and the [card of the generated dataset](dataset_card.md)
- [Formal confirmation](formal.md): what the statuses mean
- [Evaluation plan](preregistration_v2.md), written before training

A finding is a hint for a reviewer. No finding does not mean that a design is free of Trojans.
