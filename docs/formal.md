# Formal confirmation

A scan ranks source lines by score. `argus.formal` takes such a line and asks a question that has an
answer: **can the condition on this line ever be true?** The result is a proof, a trace from reset, or an
honest "not decided".

```bash
argus formal doctor                                            # which tools were found
argus formal check rtl/*.v --top top --at trigger.v:42         # the condition at a line
argus formal check rtl/*.v --module trigger --expr "count == 16'hBEEF"
```

```python
from argus.formal import Condition, FormalConfig, check_cover, confirm_alerts

files = {"trojan.v": open("trojan.v").read()}
result = check_cover(
    files, None, Condition("trojan.v", 11, "trojan_demo", "trigger_cnt == 16'hBEEF")
)
alerts = confirm_alerts(files, None, [("trojan.v", 11), ("trojan.v", 12)], FormalConfig(depth=30))
```

## Status

| Status | Meaning |
| --- | --- |
| `reachable_from_reset` | A trace from reset makes the condition true. The VCD file is the witness; `cycle` counts from the end of reset. |
| `reachable_under_abstraction` | Some value of the registers makes it true, but no trace was found within the depth and time limits. `detail` says which value, and why there is no trace. A deep counter trigger ends here. |
| `unreachable` | Proved: no value of registers and inputs makes it true, or neither the start values nor any clock edge can lead to such a value. For an alert, this holds for all code on the line. |
| `unknown` | Tool missing, time limit, unreadable design or a case where a proof would not be sound. `detail` has the reason. |

`reachable_*` does not mean "Trojan": ordinary conditions are reachable too. The status removes alerts that
cannot fire, and gives the reviewer an input sequence for those that can.

## Method

1. **Elaborate once.** The front end's normalized text gets one wire per condition in the module it belongs
   to. Yosys flattens the design, so each instance has its own copy; a hit in any instance counts.
2. **Reduce** to the condition's cone of influence.
3. **Cut-point run.** Every register, latch and memory output becomes a free value and one SAT query decides
   what is left. If a condition survives and the cone has a single clock, a second query asks whether it can
   hold one clock edge after an arbitrary state. This refutes tests of a register that can never load the value.
   If registers of the cone have start values, the condition must also be false in the state they describe.
4. **Concrete run.** `yosys-smtbmc` (the engine SymbiYosys uses) searches from reset, 30 cycles deep and at
   most 120 s by default. The VCD is parsed for the cycle and the values of the condition's signals.

### What "from reset" means

- Resets are found in the netlist: input ports that force the asynchronous or synchronous reset (or the
  reset branch of a latch) of registers in the cone. They are held active for `reset_cycles` cycles, then free.
- Registers without a reset or initial value start at 0, uninitialized memories hold 0, and undefined values
  (`x`, undriven nets) are 0. That is one possible power-up state, chosen so that a hit cannot come from a
  start state the solver made up. `detail` reports how many register bits this concerns; a hit that depends on
  many of them is weaker evidence.
- With one clock, a step is a clock cycle. With several clocks, both edges or latches, a step is half a cycle
  of the main clock; data inputs change once per cycle, while that clock is low.

### Undefined values and proofs

In the cut-point run every undefined value is free, so an `unreachable` verdict holds for all of them:

- `x` constants, undriven nets and outputs of undefined modules (which also rule out a concrete run);
- released nets: a tri-state bus or an `inout` pin that the design drives with `z` can have any value;
- memories that `$readmemh` or `$readmemb` fills, because the image is not read, even if an `initial` block
  writes to them as well;
- table entries without a value (`default: d = 8'hxx`) and bit selects outside a vector.

These cases never give a proof. The first is cut and stays `reachable_under_abstraction`, the others are
`unknown`:

- a combinational loop, because a loop without a stable value would make any statement provable;
- a net with several drivers, as the solver would assume that they agree;
- an `always` or `initial` block that assigns one of the condition's signals with `=`, because the condition may
  have seen an intermediate value;
- a missing include file, or an include name that fits several different files;
- hierarchical names (`u1.count`) in the design, for which Yosys makes up a one-bit net;
- a division by a value that may be 0, and any undefined constant that is left in the cone.

A proof makes three assumptions. Inputs, asynchronous resets included, change at most once per clock cycle.
A register without a start value holds nothing in particular before the first clock edge or reset, and that state
is not considered. Signals are 0 or 1: a simulator that also knows `x` and `z` can take an `else` or `casex`
branch that hardware never takes.

## Lines and conditions

`confirm_alerts` maps a line to the tests written on it: `if` and `?:` conditions, `case` items (with `casez` and
`casex` wildcards), and 1-bit expressions assigned to a signal. A payload line has no test, so the innermost
condition that guards it is used, negated for an `else` branch. A `case` item stands for its own match, without
the priority of earlier items; it is compared at the width and sign that all items of the `case` share. An alert
gets the strongest status among its conditions.

A line can hold more than its test. In `assign y = SAFE ? a : b;` with `SAFE = 0` the test never holds, but the
line drives `y` all the time. If all tests of a line are refuted, Argus therefore also checks the guards of the
other code on it, here `!(SAFE)`. The line is `unreachable` only if those are refuted too. It is `unknown` if some
of its code has no guard that can be checked, or if more conditions are left than two rounds of `max_conditions`
(4 by default) cover.

A 1-bit assignment such as `assign fire = count == 9;` is judged by the value 1. If it is always 0, the line is
`unreachable`, although the constant 0 is still driven.

## Tools

Search order: the folder given by `--suite` or `ARGUS_OSS_CAD_SUITE`, `yosys` on `PATH`, then the WebAssembly
build from PyPI.

- **Native:** unpack the [OSS CAD Suite](https://github.com/YosysHQ/oss-cad-suite-build) and set
  `ARGUS_OSS_CAD_SUITE` to its folder. Its own shell is not needed. On Windows the suite's Python launchers
  (`sby.exe`, `yosys-smtbmc.exe`) fail outside that shell and in paths with spaces; Argus runs the scripts
  directly.
- **PyPI:** `pip install yowasp-yosys z3-solver`. `yowasp-yosys` contains `yowasp-sby`; there is no separate
  `yowasp-sby` package on PyPI.

Argus calls `yosys-smtbmc` directly instead of through `sby`, because the cut-point run needs its own Yosys
script and one elaboration serves many conditions. With `--keep-dir`, each check leaves a `job.sby` that repeats
the concrete run with SymbiYosys.

The default solver was chosen by measurement: seconds for one check (one run each, 60 s limit for the concrete
run, OSS CAD Suite 0.72, on a machine shared with other jobs, taken before case tables were read as ROMs).

| Condition | yices | boolector | bitwuzla | z3 |
| --- | ---: | ---: | ---: | ---: |
| RS232-T300 trigger, 30 cycles, no hit | 0.27 | 0.29 | 0.30 | 1.35 |
| RS232-T200 trigger, 30 cycles, no hit | 0.39 | 0.33 | 0.41 | 0.51 |
| PIC16F84-T100, one program counter value, hit | 2.19 | 1.70 | 4.69 | 6.98 |
| AES-T1400 trigger, hit | 1.87 | 1.79 | 1.81 | 1.94 |
| AES-T2700 trigger, hit | 2.30 | 2.13 | 2.29 | 2.12 |
| AES-T2300 trigger, hit | 18.79 | 19.20 | 32.61 | time limit |
| AES-T2600 trigger, hit | 18.44 | 34.74 | time limit | time limit |

The PyPI build works the same way but is slower: `trojan_trigger.v` took 2.2 to 3.0 s with it and 0.3 s with
native tools.

## Trust-Hub triggers

`python scripts/eval/formal_trusthub.py` checks the activation condition of every Trust-Hub benchmark that has a
clean twin, and every condition on its Trojan lines. Result in
[`results/formal_trusthub.json`](../results/formal_trusthub.json) (depth 30, yices, 3 checks at a time):

| Family | Triggers | From reset | Under abstraction | Unreachable | Unknown |
| --- | ---: | ---: | ---: | ---: | ---: |
| AES | 24 | 18 | 6 | 0 | 0 |
| RS232 | 14 | 4 | 9 | 1 | 0 |
| PIC16F84 | 4 | 0 | 4 | 0 | 0 |
| wb_conmax | 2 | 1 | 1 | 0 | 0 |
| **All** | **44** | **23** | **20** | **1** | **0** |

AES-T100, T200 and T300 are always active and have no trigger. The median time per design was 2.2 s for all its
conditions, the maximum 180 s (AES-T2800). Of the 447 conditions on Trojan lines, 336 are reachable from reset, 110
under abstraction and 1 is unreachable (the RS232-T400 trigger below).

**The unreachable trigger is a defect of the benchmark.** RS232-T400 (`uart.v:86`) compares the result of a
comparison, which is 0 or 1, with a concatenation of state constants that equals `8'h4C`. The Trojan can
never activate.

**Why triggers stay under abstraction:**

- 4 were not reached within 30 cycles (RS232-T200, T300, T500, T800).
- 7 have a combinational loop in the cone (AES-T900, T1200, T1500, T1700, T1900, T2100, RS232-T100). The AES ones
  are level-sensitive counters; in RS232-T100 the trigger clears the data it is computed from.
- 9 have feedback through a transparent latch (all four PIC16F84, RS232-T2100, T2200, T2300, T2400,
  wb_conmax-T200).

**The witnesses were checked with a second tool.** `python scripts/eval/formal_replay.py` simulates all 23 in
Icarus Verilog ([`results/formal_replay.json`](../results/formal_replay.json)). With registers starting at 0, all 23
make the condition true in exactly the reported cycle. With Icarus's default start value `x`, 19 do. The other
four (AES-T2300, T2400, T2600, T2800) read AES pipeline registers that have no reset, so their traces depend on the
all-zero power-up state.

## Limits

- One condition is checked, not the payload: a reachable condition says nothing about what it does.
- Conditions that use names without a meaning at module scope (function arguments, loop variables, block-local
  registers, genvars) are skipped, as are indexed part selects (`a[i +: 4]`), which PyVerilog misreads.
- Level-sensitive counters (`always @(rst, data) count <= count + 1;`) count simulator events. They have no
  cycle-accurate hardware model, so they stay `reachable_under_abstraction`.
- The images of `$readmemh` are not loaded; such a memory reads as free (cut-point run) or 0 (concrete run), so a
  trace that depends on its content is weaker evidence. `detail` then says "memory image not loaded".
- System tasks that only print, record or stop the simulation are removed. A design with another task that Yosys
  does not know is `unknown`.

Stored results carry `argus.formal.FORMAL_VERSION`, which changes whenever a check can give another answer for the
same input.
