# Security policy

## Scope and limits of Argus

Argus is a research tool. It can miss hardware Trojans and it can flag clean logic. A clean Argus
report does not show that a design is free of Trojans. **Do not use Argus as the only check before
tape-out.** Combine it with other methods, such as formal verification, simulation, design review and
supply-chain controls.

A missed Trojan or a false alarm is a detection-quality problem, not a vulnerability. Please report it
with the bug report or benchmark request issue form.

## Supported versions

There is no released version yet. Security fixes are made on the `main` branch only.

## Reporting a vulnerability

Report vulnerabilities in Argus itself privately, through GitHub private vulnerability reporting:

<https://github.com/XploitGh0st/Project-Argus/security/advisories/new>

Do not open a public issue or pull request for a vulnerability. If the form is not available to you,
open an issue that asks for a private contact and gives no details of the problem.

Please include:

- the version (`argus --version`) or commit, the operating system and the Python version;
- the exact command and a minimal input file that shows the problem;
- what an attacker can do, and what they need in order to do it.

Examples of vulnerabilities in scope:

- a Verilog file that makes Argus run code or write files outside its output paths;
- a problem in the packaging or the CI workflow that would let someone change what users install.

There is no guaranteed response time and no bug bounty. The report stays private until a fix or a
mitigation is available, and you are credited in the advisory unless you ask not to be.

## Files that must be trusted

Two of the file types Argus reads can run code when they are loaded, by design of their formats:

- `ast.pkl` files (Python pickle), read by the graph commands;
- model files (`model.joblib`), read by `argus scan --model`.

Load them only if you made them yourself or trust their source. The model shipped in `models/v1-hgb/`
is part of this repository. That loading an untrusted file of these types runs code is known and is
not a vulnerability report by itself.

Verilog `` `include `` directives are resolved relative to the design's folder and can name any file that
your user account can read. Analyse RTL from an untrusted source in a container or a virtual machine.
