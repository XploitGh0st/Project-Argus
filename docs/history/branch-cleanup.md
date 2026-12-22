# Branch cleanup proposal (WP0 Step D)

Snapshot of every branch on 2026-12-22, taken in a local clone (`git for-each-ref`). Nothing here has
been done: no branch was deleted, no tag created, nothing pushed. Each step needs the team's approval.
"In `main`" means the branch tip is an ancestor of `main` (`git merge-base --is-ancestor`), so no
commit would be lost by deleting the branch.

## Local branches

| Branch | Last commit | Date | Author | Subject | In `main` | Proposal |
| --- | --- | --- | --- | --- | --- | --- |
| `main` | `beace74` | 2026-10-04 | Nanda Kumaran G | feat: add Project-Argus.slnx solution file for Visual Studio | — | Keep; fast-forward to `wp0-restructure` by pull request |
| `wp0-restructure` | current | 2026-12-22 | Nanda Kumaran G | (WP0 work) | no | Merge into `main` by pull request, then delete |
| `version1-trojan-pipeline` | `6061b1a` | 2026-10-24 | Nanda Kumaran G | docs: pre-register decision rules for Claims C1 and C2 prior to evaluation | no (contained in `wp0-restructure`) | Tag, then delete after the WP0 merge. 6 local commits (`059ab8d` … `6061b1a`) are not on `origin` |
| `core/argus-controller` | `beace74` | 2026-10-04 | Nanda Kumaran G | feat: add Project-Argus.slnx solution file for Visual Studio | yes | Tag `archive/core/argus-controller`, delete. Local is 11 commits ahead of `origin/core/argus-controller` (`72a1199`); all are in `main` |
| `feature/argus-ml` | `8c636da` | 2026-10-04 | Nanda Kumaran G | feat: port argus_ml to its own standalone module | yes | Tag `archive/feature/argus-ml`, delete |
| `feature/ast-to-cfg` | `fc5aea4` | 2026-10-04 | Nanda Kumaran G | feat(ast-to-cfg): standalone AST to CFG module | yes | Tag `archive/feature/ast-to-cfg`, delete |
| `feature/ast-to-dfg` | `51020ff` | 2026-10-04 | Nanda Kumaran G | feat: complete ast-to-dfg implementation with tests and golden fixtures | yes | Tag `archive/feature/ast-to-dfg`, delete |
| `feature/dependency-digraph` | `31a68ed` | 2026-10-04 | Nanda Kumaran G | feat: complete dependency-digraph merging CFG and DFG | yes | Tag `archive/feature/dependency-digraph`, delete |
| `feature/verilog-ast-parser` | `3c5736d` | 2026-10-04 | Nanda Kumaran G | feat(verilog-ast-parser): standalone Verilog to AST module | yes | Tag `archive/feature/verilog-ast-parser`, delete |
| `demo` | `beace74` | 2026-10-04 | Nanda Kumaran G | feat: add Project-Argus.slnx solution file for Visual Studio | yes | **Ask the team** |
| `archive/DFG-CFG-Computation` | `1060914` | 2026-10-03 | Nanda Kumaran G | refactor: replace vendored hw2vec with argus_ml package | yes | **Ask the team** |

## Remote branches (`origin`)

| Branch | Last commit | Date | Author | Subject | In `main` | Proposal |
| --- | --- | --- | --- | --- | --- | --- |
| `origin/main` | `beace74` | 2026-10-04 | Nanda Kumaran G | feat: add Project-Argus.slnx solution file for Visual Studio | — | Keep; protect (pull requests and green CI required) |
| `origin/version1-trojan-pipeline` | `f44ace2` | 2026-10-23 | Nanda Kumaran G | Phase 5 checkpoint: Best model artifact, scan CLI, and pipeline summary documentation | no | Delete after the WP0 merge (its commits are in `wp0-restructure`) |
| `origin/core/argus-controller` | `72a1199` | 2026-10-04 | Nanda Kumaran G | feat: setup master orchestration controller | yes | Tag `archive/core/argus-controller`, delete |
| `origin/feature/argus-ml` | `8c636da` | 2026-10-04 | Nanda Kumaran G | feat: port argus_ml to its own standalone module | yes | Delete (same tip as local) |
| `origin/feature/ast-to-cfg` | `fc5aea4` | 2026-10-04 | Nanda Kumaran G | feat(ast-to-cfg): standalone AST to CFG module | yes | Delete (same tip as local) |
| `origin/feature/ast-to-dfg` | `51020ff` | 2026-10-04 | Nanda Kumaran G | feat: complete ast-to-dfg implementation with tests and golden fixtures | yes | Delete (same tip as local) |
| `origin/feature/dependency-digraph` | `31a68ed` | 2026-10-04 | Nanda Kumaran G | feat: complete dependency-digraph merging CFG and DFG | yes | Delete (same tip as local) |
| `origin/feature/verilog-ast-parser` | `3c5736d` | 2026-10-04 | Nanda Kumaran G | feat(verilog-ast-parser): standalone Verilog to AST module | yes | Delete (same tip as local) |
| `origin/DFG-CFG-Computation` | `09809a6` | 2026-09-24 | Nanda Kumaran G | wip: commiting broken progress | yes | Tag `archive/DFG-CFG-Computation`, delete (the plan lists it as stale) |
| `origin/SAFFRON-RESEARCH` | `343b377` | 2026-08-03 | Nanda Kumaran G | Initial commit | yes | **Ask the team** |

## Suggested tags

| Tag | Commit | Meaning |
| --- | --- | --- |
| `v0.1.0` | `6061b1a` | Phase 1 state, before the restructure (tip of `version1-trojan-pipeline`) |
| `v0.2.0-dev` | the merge of `wp0-restructure` into `main` | After WP0 |
| `archive/<branch>` | each branch tip listed above as "Tag" | Keeps every deleted branch reachable |

Local `archive/DFG-CFG-Computation` is a branch, not a tag; an `archive/DFG-CFG-Computation` tag
would have the same name and make `git` refer to the two ambiguously. Decide on that branch first.
