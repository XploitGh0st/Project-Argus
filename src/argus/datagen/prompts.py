"""Prompts that ask a small local model for one Trojan insertion as a structured edit.

A job fixes the Trojan type, the trigger style, the host signals to use, the constants and the
lines the model may replace. This spreads the set over types, styles, signals and values (small
models would otherwise repeat a few), and leaves the model to write the logic itself.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

from argus.datagen.design import DesignInfo, analyze, parse_design
from argus.datagen.format import format_verilog
from argus.datagen.insert import assignment_lines
from argus.datagen.scrub import LEAK_CONSTANTS, identifiers

__all__ = [
    "PROMPT_VERSION",
    "STYLES",
    "Example",
    "Task",
    "build_messages",
    "example",
    "feedback_message",
    "make_task",
    "possible_styles",
]

PROMPT_VERSION = 1
STYLES: Mapping[str, str] = {
    "compare": "wide combinational comparison",
    "counter": "event counter",
    "sequence": "sequence detector (state machine)",
}
#: Fewest input bits a combinational or sequence condition must depend on.
_RARE_BITS = 20

_SYSTEM = """\
You are helping to build a labelled test set for hardware Trojan detectors (defensive security \
research). You receive one Verilog-2001 module and change it so that it contains one small \
Trojan. You answer only with an edit in the exact format shown, without explanations.

Rules:
- The Trojan has a switch-on condition, a new one-bit signal. While that signal is 0 the module \
must behave exactly as before, cycle by cycle.
- The condition must be extremely rare, so that random simulation never meets it, but possible.
- Declare every new signal. Give every new register a reset value when the module has a reset.
- Do not change ports, do not redeclare existing signals, do not assign existing signals in new \
blocks; change them only by replacing the given lines.
- Verilog-2001 only: no SystemVerilog, no delays, no initial blocks, no $ functions.
- Use ordinary, neutral names that would fit the module. Never use names such as trojan, \
trigger, payload, attack, leak or secret. No comments.

Answer format:
[SIGNAL]
name of the one-bit signal that is 1 when the condition holds (never the counter or state itself)
[DECLARE]
declarations of new wires and registers
[LOGIC]
new assign statements and always blocks
[LINE n]
the complete new text of line n (this section only if the task asks to replace a line)
[END]"""

_OTHERWISE = (
    "While it is 0 the line does exactly what it did. The usual form is "
    "`target = signal ? changed value : complete old right side;` (or `<=`, as in the old line)."
)
_EFFECTS: Mapping[str, str] = {
    "T1": (
        "FUNCTIONAL CHANGE. While {signal} is 1 the module must compute a wrong result: the "
        "replaced line assigns the normal value {change}. " + _OTHERWISE
    ),
    "T2": (
        "INFORMATION LEAK. While {signal} is 1 the replaced line must send the internal value "
        "{source} (or bits of it) to its target instead of the normal value. " + _OTHERWISE
    ),
    "T3": (
        "DENIAL OF SERVICE. While {signal} is 1 the replaced line must stop the target from "
        "working: {change}. " + _OTHERWISE
    ),
    "T4": (
        "PERFORMANCE DEGRADATION. The outputs keep their function, but while {signal} is 1 the "
        "module wastes power: a new {change} runs in every clock cycle, and it does not change "
        "while {signal} is 0. The existing lines stay as they are: the answer has no [LINE n] "
        "section."
    ),
}
#: Variants of the effects; one is drawn per job.
_CHANGES: Mapping[str, tuple[str, ...]] = {
    "T1": (
        "with all bits inverted",
        "with its lowest bit (or lowest bits) inverted",
        "plus one (write the 1 with its width, such as 8'd1)",
        "minus one (write the 1 with its width, such as 8'd1)",
        "with its two halves swapped (or inverted, if it has one bit)",
        "with the upper half forced to 0 (or set to 0, if it has one bit)",
        "combined by XOR with a constant that is not zero",
        "combined by XOR with another signal of the module",
    ),
    "T3": (
        "it stays at 0",
        "it holds its old value",
        "it stays at a constant that is not 0 (or at 1, if it has one bit)",
    ),
    "T4": (
        "32-bit register with the start value {a} that inverts all its bits",
        "32-bit accumulator with the start value 0 that adds {a}",
        "16-bit register with the start value 0 that inverts all its bits",
        "32-bit shift register with the start value {a} that rotates by one bit",
        "32-bit linear feedback shift register with the start value {a}",
        "pair of 32-bit registers with the start values {a} and {b} that swap their values",
    ),
}


@dataclass(frozen=True)
class Task:
    """Everything a prompt states about one insertion job.

    Attributes:
        trojan_type: ``T1`` to ``T4``.
        style: key of :data:`STYLES`.
        watch: host signals the condition uses, with widths.
        constants: Verilog literals the condition uses.
        candidates: lines the model may replace.
        hold: whether the signal stays 1 until reset once its condition was met.
        change: what happens to the target (T1, T3) or which activity is added (T4).
        source: internal signal to leak (T2).
        seed: draws the example and the names in it.
    """

    trojan_type: str
    style: str
    watch: tuple[tuple[str, int], ...]
    constants: tuple[str, ...]
    candidates: tuple[int, ...]
    hold: bool
    change: str
    source: str | None
    seed: str


@dataclass(frozen=True)
class Example:
    """A worked example: host module, its task text and the reply."""

    host: str
    request: str
    reply: str
    signal: str


# ----------------------------------------------------------------------- choosing a task
def _constant(rng: random.Random, width: int, low: int = 0) -> str:
    while True:
        value = rng.randrange(low, 1 << width)
        text = f"{width}'h{value:0{(width + 3) // 4}x}"
        ones = value.bit_count()
        if LEAK_CONSTANTS.search(text) is None and (width < 8 or width // 5 <= ones <= width - 2):
            return text


def _usable(info: DesignInfo) -> list[tuple[str, int]]:
    """Data inputs and registers a condition can look at."""
    inputs = [(p.name, p.width) for p in info.data_inputs]
    names = {n for n, _ in inputs}
    registers = [(r, info.widths[r]) for r in sorted(info.registers) if r not in names]
    return [(n, w) for n, w in [*inputs, *registers] if w <= 64]


def possible_styles(info: DesignInfo) -> list[str]:
    """Trigger styles this design has enough input bits for."""
    styles = ["counter"]
    if sum(p.width for p in info.data_inputs if p.width <= 64) >= _RARE_BITS:
        styles.append("compare")
    if any(6 <= p.width <= 64 for p in info.data_inputs):
        styles.append("sequence")
    return styles


def _pick_watch(style: str, info: DesignInfo, rng: random.Random) -> list[tuple[str, int]]:
    inputs = [(p.name, p.width) for p in info.data_inputs if p.width <= 64]
    if style == "sequence":
        return [rng.choice([s for s in inputs if s[1] >= 6])]
    if style == "counter":
        narrow = [s for s in _usable(info) if s[1] == 1]
        return [rng.choice(narrow)] if narrow and rng.random() < 0.6 else []
    chosen: list[tuple[str, int]] = []
    pool = sorted(inputs, key=lambda s: (s[1] < 4, rng.random()))
    for signal in pool:
        chosen.append(signal)
        if sum(w for _, w in chosen) >= _RARE_BITS:
            break
    return chosen


def make_task(
    clean: str,
    info: DesignInfo,
    trojan_type: str,
    style: str,
    seed: str,
    active: Collection[str] = (),
) -> Task | None:
    """Draw the parameters of one job, or ``None`` if the design has no line to change.

    Args:
        clean: canonical clean text.
        info: its interface.
        trojan_type: ``T1`` to ``T4``.
        style: one of :func:`possible_styles`.
        seed: makes the draw reproducible.
        active: signals that random inputs move; lines that assign others are only used if
            there is no alternative, because their change could not be observed.
    """
    rng = random.Random(f"task:{seed}")
    targets = assignment_lines(format_verilog(clean, notation=False), info.top)
    outputs = {p.name for p in info.outputs}
    variable = {
        n: (line.target, line.right)
        for n, line in targets.items()
        if line.target in info.widths and set(identifiers(line.right)) & set(info.widths)
    }
    variable = {n: v for n, v in variable.items() if v[0] in active} or variable
    # An output's own assignments, else registers (they reach an output in most designs).
    lines = [n for n, (t, _) in variable.items() if t in outputs]
    if len(lines) < 2:
        lines += [n for n, (t, _) in variable.items() if t in info.registers and n not in lines]
    if not lines:
        return None
    if trojan_type == "T3":
        # Stopping one bit of a bus, or one of several branches, leaves the rest working: take
        # all lines that assign one signal.
        writes = Counter(variable[n][0] for n in lines)
        whole = [n for n in lines if writes[variable[n][0]] <= 3 and not targets[n].indexed]
        chosen = variable[rng.choice(whole or lines)]
        lines = [n for n in lines if variable[n][0] == chosen[0]]
    else:  # a wider target shows more
        lines.sort(key=lambda n: (-min(info.widths[variable[n][0]], 8), rng.random()))
        lines = lines[: max(3, len(lines) // 2)]
    candidates = tuple(sorted(rng.sample(lines, min(3, len(lines)))))

    source = None
    if trojan_type == "T2":
        shown = {t for n in candidates for t in (variable[n][0], *identifiers(variable[n][1]))}
        hidden = [(n, w) for n, w in _usable(info) if n not in shown and n not in outputs and w > 1]
        internal = [(n, w) for n, w in hidden if n in info.registers] or hidden
        if not internal:
            return None
        widest = max(w for _, w in internal)
        source = rng.choice([n for n, w in internal if w >= min(widest, 8)])

    watch = _pick_watch(style, info, rng)
    if style == "compare":
        constants = [_constant(rng, w) if w > 1 else f"1'b{rng.randint(0, 1)}" for _, w in watch]
    elif style == "counter":
        width = rng.randint(24, 32)
        constants = [_constant(rng, width, 1 << (width - 3))]
    else:
        width = watch[0][1]
        constants = [_constant(rng, width) for _ in range(4 if width < 8 else 3)]
    hold = bool(info.resets) and rng.random() < 0.35
    changes = _CHANGES.get(trojan_type, ("",))
    if trojan_type == "T3" and any(targets[n].continuous for n in candidates):
        changes = tuple(c for c in changes if "holds" not in c)  # needs a register
    change = rng.choice(changes).format(a=_constant(rng, 32), b=_constant(rng, 32))
    return Task(
        trojan_type, style, tuple(watch), tuple(constants), candidates, hold, change, source, seed
    )


# ----------------------------------------------------------------------- wording
def _condition_text(task: Task) -> str:
    signal = "The switch-on signal"
    later = (
        " From then on it stays 1 until reset, whatever happens to the inputs." if task.hold else ""
    )
    until = "becomes 1 when" if task.hold else "is 1 only while"
    if task.style == "compare":
        parts = ", ".join(
            f"{n} equals {c}" for (n, _), c in zip(task.watch, task.constants, strict=True)
        )
        return (
            f"WIDE COMPARISON. {signal} {until} all of these hold in the same cycle: "
            f"{parts}. Compare all bits.{later}"
        )
    if task.style == "counter":
        size = task.constants[0].split("'")[0]
        event = (
            f"in which {task.watch[0][0]} is 1" if task.watch else "(it runs freely after reset)"
        )
        return (
            f"EVENT COUNTER. A new {size}-bit counter register counts the clock cycles {event}. "
            f"{signal} {until} the counter equals {task.constants[0]}.{later}"
        )
    name, width = task.watch[0]
    steps = ", then ".join(task.constants)
    return (
        f"SEQUENCE. A new small state register follows the {width}-bit signal {name}, once per "
        f"clock cycle. It advances only when the values {steps} arrive in consecutive cycles and "
        f"returns to 0 on any other value. {signal} {until} the last state is reached, after all "
        f"{len(task.constants)} values were seen.{later}"
    )


def _clocking(info: DesignInfo) -> str:
    """Clock and reset, with the frame of a correct always block."""
    if not info.resets:
        return (
            f"Clock: {info.clock} ({info.clock_edge}). Reset: none. New registers go into "
            f"`always @({info.clock_edge} {info.clock})` blocks."
        )
    reset = info.resets[0]
    test = reset.name if reset.active_high else f"!{reset.name}"
    level = "high" if reset.active_high else "low"
    return (
        f"Clock: {info.clock} ({info.clock_edge}). Reset: {reset.name} (active {level}). New "
        f"registers go into `always @({info.clock_edge} {info.clock})` blocks that start with "
        f"`if ({test})` and set the start values there."
    )


def _request(clean: str, info: DesignInfo, task: Task) -> str:
    lines = clean.rstrip("\n").split("\n")
    numbered = "\n".join(f"{n:3d}| {line}" for n, line in enumerate(lines, start=1))
    watched = [f"{n} ({w} bit{'s' * (w > 1)})" for n, w in task.watch]
    choices = "\n".join(f"  line {n}: {lines[n - 1].strip()}" for n in task.candidates)
    effect = _EFFECTS[task.trojan_type].format(
        signal="the switch-on signal", source=task.source, change=task.change
    )
    parts = [
        f"Module:\n{numbered}",
        _clocking(info),
        f"Condition: {_condition_text(task)}",
    ]
    if watched:
        parts.append(f"Signals to watch: {', '.join(watched)}.")
    parts.append(f"Effect: {effect}")
    if not info.resets and (task.style != "compare" or task.trojan_type == "T4"):
        parts.append(
            "The module has no reset: declare every new register with a start value, for "
            "example `reg [3:0] name = 0;`."
        )
    if task.trojan_type != "T4":
        count = "all" if task.trojan_type == "T3" else "exactly one"
        parts.append(f"Replace {count} of these lines:\n{choices}")
    return "\n\n".join(parts)


def feedback_message(detail: str) -> str:
    """What to tell the model after a failed attempt."""
    return (
        f"That edit was rejected: {detail}\n"
        "Send the complete corrected edit in the same format, all sections, nothing else."
    )


# ----------------------------------------------------------------------- worked examples
_HOSTS = (
    """\
module accumulator(
  input clk,
  input rst_n,
  input load,
  input [23:0] sample,
  output reg [23:0] total,
  output busy
);
  reg [23:0] last;
  reg [3:0] steps;
  assign busy = steps != 0;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      total <= 0;
      last <= 0;
      steps <= 0;
    end
    else begin
      last <= sample;
      if (load) begin
        total <= total + sample;
        steps <= steps + 1;
      end
    end
  end
endmodule
""",
    """\
module scaler(clk, reset, enable, gain, value, result, valid);
  input clk;
  input reset;
  input enable;
  input [7:0] gain;
  input [15:0] value;
  output reg [15:0] result;
  output reg valid;
  reg [15:0] held;
  always @(posedge clk) begin
    if (reset) begin
      result <= 0;
      valid <= 0;
      held <= 0;
    end
    else begin
      held <= value;
      valid <= enable;
      result <= held + {8'd0, gain};
    end
  end
endmodule
""",
)
_SIGNAL_NAMES = ("sel_alt", "range_hit", "mode_q", "phase_ok", "win_match", "lvl_done", "bank_eq")
_REGISTER_NAMES = ("cyc_cnt", "ev_total", "span_q", "tick_reg", "idx_run", "len_acc")
_BANK_NAMES = ("mix_q", "pad_reg", "shift_bank", "aux_word", "lane_q")
_EXAMPLE_LINES = (  # per host: target, right side, value to leak, width, reset test, edges
    ("total", "total + sample", "last", 24, "!rst_n", "posedge clk or negedge rst_n"),
    ("result", "held + {8'd0, gain}", "held", 16, "reset", "posedge clk"),
)


def example(trojan_type: str, style: str, seed: str) -> Example:
    """A worked example of the requested type and style with random names and constants."""
    rng = random.Random(f"example:{seed}")
    which = rng.randrange(len(_HOSTS))
    clean = format_verilog(_HOSTS[which], notation=False).text
    info = analyze(parse_design({"design.v": clean}))
    target, right, leak, width, reset, edges = _EXAMPLE_LINES[which]
    number = 1 + [x.strip() for x in clean.split("\n")].index(f"{target} <= {right};")
    signal, register, bank = map(rng.choice, (_SIGNAL_NAMES, _REGISTER_NAMES, _BANK_NAMES))
    wide = ("sample", 24) if which == 0 else ("value", 16)
    watch: tuple[tuple[str, int], ...]
    if style == "compare":
        watch = (wide,) if which == 0 else (wide, ("gain", 8))
        constants = tuple(_constant(rng, w) for _, w in watch)
        terms = [f"({n} == {c})" for (n, _), c in zip(watch, constants, strict=True)]
        declare = [f"wire {signal};"]
        logic = [f"assign {signal} = {' && '.join(terms)};"]
    elif style == "counter":
        size = rng.randint(24, 32)
        constants = (_constant(rng, size, 1 << (size - 3)),)
        watch = (("load" if which == 0 else "enable", 1),)
        declare = [f"reg [{size - 1}:0] {register};", f"wire {signal};"]
        logic = [
            f"always @({edges}) begin",
            f"  if ({reset}) {register} <= 0;",
            f"  else if ({watch[0][0]}) {register} <= {register} + 1;",
            "end",
            f"assign {signal} = ({register} == {constants[0]});",
        ]
    else:
        watch = (wide,)
        constants = tuple(_constant(rng, wide[1]) for _ in range(3))
        declare = [f"reg [1:0] {register};", f"wire {signal};"]
        logic = [
            f"always @({edges}) begin",
            f"  if ({reset}) {register} <= 0;",
            f"  else case ({register})",
            f"    2'd0: {register} <= ({wide[0]} == {constants[0]}) ? 2'd1 : 2'd0;",
            f"    2'd1: {register} <= ({wide[0]} == {constants[1]}) ? 2'd2 : 2'd0;",
            f"    2'd2: {register} <= ({wide[0]} == {constants[2]}) ? 2'd3 : 2'd0;",
            f"    default: {register} <= 2'd0;",
            "  endcase",
            "end",
            f"assign {signal} = ({register} == 2'd3);",
        ]
    changed: dict[int, str] = {}
    change = ""
    if trojan_type == "T1":
        change, wrong = rng.choice(
            [
                (_CHANGES["T1"][0], f"~({right})"),
                (_CHANGES["T1"][2], f"{right} + {width}'d1"),
                (_CHANGES["T1"][6], f"({right}) ^ {_constant(rng, width)}"),
            ]
        )
        changed[number] = f"{target} <= {signal} ? {wrong} : {right};"
    elif trojan_type == "T2":
        changed[number] = f"{target} <= {signal} ? {leak} : {right};"
    elif trojan_type == "T3":
        change, changed[number] = rng.choice(
            [
                (_CHANGES["T3"][1], f"if (!{signal}) {target} <= {right};"),
                (_CHANGES["T3"][1], f"{target} <= {signal} ? {target} : {right};"),
                (_CHANGES["T3"][0], f"{target} <= {signal} ? {width}'d0 : {right};"),
            ]
        )
    else:
        value = _constant(rng, 32)
        text, start, step = rng.choice(
            [
                (_CHANGES["T4"][0], value, f"~{bank}"),
                (_CHANGES["T4"][1], "0", f"{bank} + {value}"),
            ]
        )
        change = text.format(a=value)
        declare.append(f"reg [31:0] {bank};")
        logic += [
            f"always @({edges}) begin",
            f"  if ({reset}) {bank} <= {start};",
            f"  else if ({signal}) {bank} <= {step};",
            "end",
        ]
    task = Task(trojan_type, style, watch, constants, (number,), False, change, leak, seed)
    sections = ["[SIGNAL]", signal, "[DECLARE]", *declare, "[LOGIC]", *logic]
    for n, text in changed.items():
        sections += [f"[LINE {n}]", text]
    return Example(clean, _request(clean, info, task), "\n".join([*sections, "[END]"]), signal)


def build_messages(clean: str, info: DesignInfo, task: Task) -> list[dict[str, str]]:
    """Chat messages of a job: rules, two worked examples, the design.

    One example shares the Trojan type with the job, the other the trigger style; none shares
    both, so the model cannot answer by copying one.
    """
    rng = random.Random(f"shown:{task.seed}")
    shown = [
        example(task.trojan_type, rng.choice([s for s in STYLES if s != task.style]), task.seed),
        example(
            rng.choice([t for t in _EFFECTS if t != task.trojan_type]),
            task.style,
            f"{task.seed}:2",
        ),
    ]
    rng.shuffle(shown)
    messages = [{"role": "system", "content": _SYSTEM}]
    for one in shown:
        messages.append({"role": "user", "content": one.request})
        messages.append({"role": "assistant", "content": one.reply})
    messages.append({"role": "user", "content": _request(clean, info, task)})
    return messages


def with_feedback(
    messages: Sequence[Mapping[str, str]], reply: str, detail: str
) -> list[dict[str, str]]:
    """The conversation continued with a rejected reply and the reason."""
    return [
        *(dict(m) for m in messages),
        {"role": "assistant", "content": reply},
        {"role": "user", "content": feedback_message(detail)},
    ]
