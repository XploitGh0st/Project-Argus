# Golden: Phase 1 scan of `trojan_trigger.v`

Both files were produced by the **pre-restructure** code (branch `version1-trojan-pipeline`,
commit `6061b1a`, old `modules/*` layout), before WP0 moved anything:

- `trojan_trigger.digraph.json`: the digraph built by the steps of `scripts/scan.py`
  (normalize, parse, CFG, DFG, merge), dumped with `json.dumps(d, indent=2, sort_keys=True)`.
- `trojan_trigger.scan.json`: the output of
  `python scripts/scan.py --target <fixture> --format json` with the machine-specific
  `target` field removed (scikit-learn 1.9.1, the version the model was saved with).

`tests/unit/test_scan.py` and `tests/unit/test_cli.py` check that the restructured package
still produces them. Do not regenerate these files with the new code: their purpose is to
pin the behaviour from before the restructure.
