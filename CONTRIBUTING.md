# Contributing to Project Argus

Bug reports, fixes, tests, documentation and benchmark proposals are welcome. By taking part you agree
to the [code of conduct](CODE_OF_CONDUCT.md). Report vulnerabilities as described in
[SECURITY.md](SECURITY.md), not in a public issue. Contributions are released under the
[MIT license](LICENSE) of the project.

For a large change, open an issue first so that the approach can be agreed before you write the code.

## Development setup

You need Python 3.10, 3.11 or 3.12, Git, and GNU make.

```bash
git clone https://github.com/XploitGh0st/Project-Argus.git
cd Project-Argus
make setup
```

`make setup` creates `.venv`, installs Argus with the `dev` and `ml` extras (this downloads PyTorch) and
installs the pre-commit hooks. The `make` targets use `.venv` when it exists.

Without make, or to skip PyTorch, which the default tests do not need:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pre-commit install
```

On Windows, run make from Git Bash; `winget install ezwinports.make` installs it.

## Commands

| Task | Make target | Without make |
| --- | --- | --- |
| Fast tests | `make test` | `python -m pytest` |
| All tests, including `slow` and `formal` | `make test-all` | `python -m pytest -m ""` |
| Lint and format check | `make lint` | `ruff check .` and `ruff format --check .` |
| Apply formatting and safe fixes | `make format` | `ruff format .` and `ruff check --fix .` |
| Regenerate golden files | `make golden` | see [Golden files](#golden-files) |
| Re-run Phase 1 | `make reproduce-v1` | `PYTHONHASHSEED=0 python scripts/reproduce_v1.py` |

`make reproduce-v1` needs the Trust-Hub files ([docs/datasets.md](docs/datasets.md)) and the `ml` extra.
It currently does not match the stored Phase 1 results within the tolerance; the cause is in
[CHANGELOG.md](CHANGELOG.md).

CI runs the lint commands, and the fast tests on Linux, macOS and Windows with Python 3.10, 3.11 and
3.12. A mypy job also runs but does not block a merge.

## Branches and commits

Work on a branch and open a pull request against `main`. Branch names:

- `wp<N>-<topic>` for a work package, for example `wp1-line-provenance`;
- `fix/<topic>` for a bug fix.

Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/):

```text
fix: keep the line count when an include file is missing
feat(graph): add line numbers to DFG nodes
```

Types used here are `feat`, `fix`, `docs`, `test`, `refactor`, `style`, `build`, `ci` and `chore`. Keep
each commit to one change. Move files with `git mv` in a commit of their own, so that
`git log --follow` still works.

## Code rules

- Ruff formats and lints the code; the line length is 100.
- Everything in `src/` has type hints. Public functions have Google-style docstrings.
- Handle errors where you can say something useful. The command line exits with 2 on a usage or input
  error.
- Signal names, instance names and node IDs must never become model features.
- Thresholds and hyperparameters come from training or validation data, never from a test split.
- Every number in a report or document comes from a script and a committed results file.
- `scripts/v1/`, `results/v1/`, `models/v1-hgb/` and `docs/history/` are the Phase 1 record. Do not
  change them, except to keep the scripts running after a move.

## Tests, fixtures and golden files

Tests in `tests/unit/` mirror `src/argus/`. Every new behaviour needs at least one test that uses a
fixture. Mark a long test with `@pytest.mark.slow`, and a test that runs Yosys or SymbiYosys with
`@pytest.mark.formal`; both are left out of the default run.

### Add a Verilog fixture

1. Write a small design yourself, or use one whose license allows redistribution and keep its notice.
   Never use Trust-Hub files.
2. Put it in `tests/fixtures/verilog/`. A design with several files gets its own folder.
3. Use it in a test that checks specific values, such as the top module, a node or an edge.

### Golden files

Golden files in `tests/fixtures/golden/` store the expected graph output. The DFG and FSM golden files
are built from the mock syntax trees in `tests/fixtures/ast_builders.py`. To add one:

1. Write a `build_<name>()` function in `ast_builders.py` and add it to `ALL_BUILDERS`.
2. Run `make golden`, or without make:

   ```bash
   python tests/fixtures/golden/make_golden_dfg.py
   python tests/fixtures/golden/make_golden_cfg.py
   ```

3. Add the name to the list in `tests/unit/graph/test_dfg.py` (`test_fsm.py` reads `ALL_BUILDERS`). Also check
   the important parts by hand in a test, so that a wrong golden file cannot pass unnoticed.
4. Read `git diff tests/fixtures/golden tests/fixtures/ast_pkl`, commit the files, and explain any
   change to an existing golden file in the pull request.

Never edit golden files by hand. `tests/fixtures/golden/v1/scan/` records the behaviour from before the
restructure and must not be regenerated.

## Propose a benchmark

Open a [benchmark request](https://github.com/XploitGh0st/Project-Argus/issues/new?template=benchmark_request.yml).
A useful benchmark has:

- a public source that anyone can download, fixed to a version or commit;
- a known license, for the base design as well as for the inserted Trojan;
- Verilog RTL (VHDL is out of scope);
- for a Trojan design, a clean version of the same design, and a description of the trigger and payload;
- a note on whether its base design is already in another set. Shared base designs must not end up in
  both training and test data.

Do not attach or commit the benchmark files. A set that is accepted gets a folder in `data/` with a
README (download steps and layout), a `manifest.json` and a `SHA256SUMS` file, which
`argus data checksums` writes and `argus data verify` checks. [docs/datasets.md](docs/datasets.md)
describes the current sets.

## Pull requests and review

Before you open a pull request:

1. Run `make lint` and `make test`.
2. Add an entry under "Unreleased" in `CHANGELOG.md` that says what changed and which results it affects.
3. Update the documentation if a command, a file format or a result changed.
4. Fill in the pull request template.

Review rules:

- CI must be green, apart from the mypy job.
- One reviewer who did not write the change, if possible from another workstream, must approve it.
- A change to golden files or to anything in `results/` needs an explanation that the reviewer has checked.
- A pull request that leaves `main` broken or adds an unexplained number is not merged.
