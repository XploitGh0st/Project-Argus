## What changed

<!-- What the change does and why. Link the issue: "Fixes #123". -->

## Work package

<!-- WP0 to WP9, or "none". -->

## Tests

<!-- Tests added or changed, and the commands you ran. -->

## Results affected

<!-- "None", or which files in results/ change, why, and the command that regenerates them. -->

## Checklist

- [ ] `make lint` passes (`ruff check .` and `ruff format --check .`)
- [ ] `make test` passes
- [ ] New behaviour has a test that uses a fixture
- [ ] Golden files changed only through `make golden`, and I reviewed the diff
- [ ] `CHANGELOG.md` has an entry under "Unreleased"
- [ ] Every new number comes from a script and a committed results file
- [ ] No Trust-Hub files or other benchmark RTL that may not be redistributed
