"""Verilog and Yosys inputs of a check, and the analysis of the condition's logic cone.

The design is elaborated once per batch of conditions: each condition ``i`` becomes a wire
``argus_cond_<i>`` in its module, next to copies ``argus_sig_<i>_<k>`` of the signals it
reads. Yosys flattens the design; every instance then has its own ``argus_cond_<i>``. Each
condition is checked on its own cone of influence (:func:`abstract_script`), and the concrete
run wraps that cone in a harness (:func:`harness`) which drives reset and counts cycles.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from argus.formal.conditions import declared_signals
from argus.formal.types import Condition
from argus.frontend.artifact import ASTArtifact
from argus.frontend.normalize import KEYWORDS, expand_macros, tokenize

__all__ = [
    "Cone",
    "Hit",
    "Instrumented",
    "abstract_script",
    "analyze_cone",
    "elaborate_script",
    "harness",
    "instrument",
    "parse_hits",
    "smt_script",
    "step_script",
]

HARNESS = "argus_harness"
_HIT = re.compile(r"^([^/]+)/((?:.*\.)?)argus_cond_(\d+)$")
_RESET_NAME = re.compile(
    r"(?<![A-Za-z])(?:sys|core|ext|glb|hw|[ainmspx])?_?(?:rst|reset|clr|clear)", re.IGNORECASE
)
# What a system task call follows when it is part of an expression.
_EXPRESSION = frozenset("= ( , + - * / % & | ^ < > ? ~ ! { [".split())
_FLIP_FLOPS = (
    "ff dff dffe adff adffe aldff aldffe sdff sdffe sdffce dffsr dffsre sr dlatch adlatch dlatchsr"
).split()
_STATE_CELLS = " ".join(f"t:${name}" for name in [*_FLIP_FLOPS, "mem", "mem_v2"])


# ------------------------------------------------------------------------------- Verilog
@dataclass(frozen=True)
class Instrumented:
    """The design text with condition wires.

    Attributes:
        text: Verilog for Yosys.
        signals: per condition, the signal names behind ``argus_sig_<i>_<k>``.
        notes: what was removed from the design.
    """

    text: str
    signals: tuple[tuple[str, ...], ...]
    notes: tuple[str, ...] = ()


def _expand(source: str, expr: str) -> str:
    """Expand macros in ``expr`` as if it stood at the end of the design."""
    return expand_macros(f"{source}\n{' '.join(expr.split())}").rsplit("\n", 1)[1].strip()


def _drop_system_tasks(text: str) -> tuple[str, list[str]]:
    """Remove statement-level system tasks (``$display(...)`` -> nothing), keeping lines."""
    tokens = tokenize(text)
    edits: list[tuple[int, int]] = []
    names: set[str] = set()
    for i, token in enumerate(tokens):
        if token.kind != "system" or i == 0:
            continue
        if tokens[i - 1].text in _EXPRESSION:
            continue
        j = i + 1
        while j < len(tokens) and tokens[j].text != ";":
            j += 1
        if j == len(tokens):
            continue
        edits.append((token.start, tokens[j].start))
        names.add(token.text)
    for start, end in reversed(edits):
        text = text[:start] + "\n" * text.count("\n", start, end) + text[end:]
    notes = ["memory image not loaded"] if names & {"$readmemh", "$readmemb"} else []
    return text, notes


def instrument(
    artifact: ASTArtifact, conditions: Sequence[Condition], source: str | None = None
) -> Instrumented:
    """Add a wire per condition to the module it belongs to.

    Args:
        artifact: the parsed design.
        conditions: conditions; every ``module`` must exist in the design.
        source: comment-free source with its ``define`` directives, to expand macros in the
            expressions; default: the normalized text, in which no macros are left.

    Raises:
        KeyError: a condition names an unknown module.
    """
    text, notes = _drop_system_tasks(artifact.text)
    lines = text.split("\n")
    added: dict[str, list[str]] = {}
    signals: list[tuple[str, ...]] = []
    for i, condition in enumerate(conditions):
        if condition.module not in artifact.module_spans:
            raise KeyError(condition.module)
        expr = _expand(source or "", condition.expr) if "`" in condition.expr else condition.expr
        expr = " ".join(expr.split())
        declared = declared_signals(artifact, condition.module)
        tokens = tokenize(expr)
        used = tuple(
            dict.fromkeys(
                t.text
                for k, t in enumerate(tokens)
                if t.kind == "ident"
                and t.text not in KEYWORDS
                and t.text in declared
                and (k == 0 or tokens[k - 1].text != ".")
            )
        )
        signals.append(used)
        code = [f"(* keep *) wire argus_cond_{i} = ({expr} ) ? 1'b1 : 1'b0;"]
        code += [
            f"(* keep *) wire [$bits({name} )-1:0] argus_sig_{i}_{k} = {name} ;"
            for k, name in enumerate(used)
        ]
        added.setdefault(condition.module, []).extend(code)

    for name, (_, last) in artifact.module_spans.items():
        if name not in added:
            continue
        # Several modules may end on one line; take this module's own `endmodule`.
        same = [n for n, span in artifact.module_spans.items() if span[1] == last]
        ends = [m.start() for m in re.finditer(r"\bendmodule\b", lines[last - 1])]
        at = ends[same.index(name)]
        line = lines[last - 1]
        lines[last - 1] = f"{line[:at]} {' '.join(added[name])} {line[at:]}"
    return Instrumented("\n".join(lines) + "\n", tuple(signals), tuple(notes))


# --------------------------------------------------------------------------------- Yosys
def elaborate_script(top: str, missing: Iterable[str] = ()) -> str:
    """Read ``design.v``, flatten it and keep only the logic that drives conditions.

    Undefined values (``x``, undriven nets, outputs of missing modules) become free
    ``$anyseq`` values before any optimization can pick a value for them.
    """
    drop = [f"delete t:{name}" for name in missing]
    return "\n".join(
        [
            "read_verilog design.v",
            f"hierarchy -top {_identifier(top)}",
            *drop,
            "proc -noopt",  # opt_expr would fold away `y = ~y` before it is seen
            "flatten",
            "delete t:$print t:$check t:$assert t:$assume t:$cover t:$live t:$fair",
            "delete -port i:* o:* %i",  # an inout is driven by the design or free
            "delete -output o:*",
            "opt_clean",
            "setundef -undriven -anyseq",
            "memory_collect",
            "opt_clean",
            "tee -q -o hits.txt select -list w:*argus_cond_*",
            "write_rtlil full.il",
            "",
        ]
    )


@dataclass(frozen=True)
class Hit:
    """One instance of a condition wire in the flattened design."""

    condition: int
    top: str
    instance: str  # dotted path, empty for the top module

    @property
    def prefix(self) -> str:
        """Prefix of the instance's signals in the flattened design."""
        return f"{self.instance}." if self.instance else ""


def parse_hits(text: str) -> list[Hit]:
    """Read ``hits.txt``."""
    hits = []
    for line in text.splitlines():
        match = _HIT.match(line.strip())
        if match:
            hits.append(Hit(int(match.group(3)), match.group(1), match.group(2).rstrip(".")))
    return hits


def _identifier(name: str) -> str:
    return name if re.fullmatch(r"[A-Za-z_]\w*", name) else f"\\{name.lstrip(chr(92))}"


def abstract_script(hits: Sequence[Hit], n_signals: int, timeout: float) -> str:
    """Reduce to one condition's cone, then decide it with all state free.

    Writes ``cone.il`` and ``cone.json`` (the cone with its state, for the concrete run) and
    proves ``argus_hits == 0`` after replacing every register, latch and memory output by a
    free value. Combinational loops, listed in ``loops.txt``, are cut in both. ``hits`` must
    not be empty.
    """
    index = hits[0].condition
    shown = [f"\\{h.prefix}argus_sig_{index}_{k}" for h in hits[:1] for k in range(n_signals)]
    return "\n".join(
        [
            "read_rtlil ../full.il",
            "setattr -unset keep w:*argus_cond_* w:*argus_sig_*",
            f"setattr -set keep 1 w:*argus_cond_{index} w:*argus_sig_{index}_*",
            f"add -output argus_hits {len(hits)}",
            *(
                f"connect -set argus_hits[{n}] \\{h.prefix}argus_cond_{index}"
                for n, h in enumerate(hits)
            ),
            "opt_clean",
            # A combinational loop without a stable value would make every proof succeed.
            # Vector cells that only shift bits look like loops until they are split.
            "scc -set_attr argus_word_loop 1",
            "simplemap a:argus_word_loop",
            "tee -q -o loops.txt scc -set_attr argus_loop 1",
            "cutpoint a:argus_loop",
            "opt -keepdc",
            "setundef -undriven -anyseq",
            "opt_clean",
            "tee -q -o cone_check.txt check",
            "write_json cone.json",
            "write_rtlil cone.il",
            "memory_map -rom-only",
            f"cutpoint {_STATE_CELLS}",
            "opt_clean",
            "tee -q -o cut_check.txt check",
            f"sat -timeout {max(1, int(timeout))} -prove argus_hits 0 "
            + " ".join(f"-show {name}" for name in shown),
            "",
        ]
    )


def step_script(timeout: float) -> str:
    """Decide whether the condition can hold one clock edge after an arbitrary state.

    The cut-point run cannot refute a condition that only reads a register
    (``if (fire)`` with ``fire <= x == 1 && x == 2``), because it frees that register. Here
    all registers are free before the edge and take their next value after it. Only for a
    cone with one clock.
    """
    return "\n".join(
        [
            "read_rtlil cone.il",
            "memory_map -rom-only",
            "cutpoint t:$mem t:$mem_v2",
            "async2sync",
            "opt_clean",
            f"sat -timeout {max(1, int(timeout))} -seq 2 -prove-skip 1 -prove argus_hits 0",
            "",
        ]
    )


# ------------------------------------------------------------------------- cone analysis
@dataclass(frozen=True)
class Cone:
    """What the concrete run needs to know about a condition's cone.

    Attributes:
        top: name of the flattened module.
        inputs: input ports with their widths.
        clock: input port that clocks the most registers, or ``None``.
        other_clocks: further input ports that clock registers.
        single_clock: whether every register uses the same edge of ``clock``.
        resets: input port to the level that activates it.
        state_bits: register and memory bits in the cone.
        unset_bits: register bits with neither a detected reset nor an initial value.
        preset_bits: register bits with an initial value but no detected reset.
        free_values: ``x`` or undriven values (or missing modules) in the cone.
    """

    top: str
    inputs: Mapping[str, int]
    clock: str | None
    other_clocks: tuple[str, ...]
    single_clock: bool
    resets: Mapping[str, int]
    state_bits: int
    unset_bits: int
    preset_bits: int
    free_values: int


@dataclass
class _Netlist:
    drivers: dict[int, tuple[Mapping[str, Any], int]] = field(default_factory=dict)
    ports: dict[int, tuple[str, int]] = field(default_factory=dict)  # 1-bit inputs

    def level(self, bit: Any, port: str, value: int, budget: list[int]) -> int | None:
        """Value of ``bit`` when 1-bit input ``port`` is ``value`` and all else is unknown."""
        if isinstance(bit, str):
            return {"0": 0, "1": 1}.get(bit)
        if bit in self.ports:
            return value if self.ports[bit][0] == port else None
        if bit not in self.drivers or budget[0] <= 0:
            return None
        budget[0] -= 1
        cell, position = self.drivers[bit]
        kind, pins = cell["type"], cell["connections"]

        def bits(pin: str) -> list[int | None]:
            return [self.level(b, port, value, budget) for b in pins[pin]]

        def at(pin: str) -> int | None:
            wires = pins[pin]
            return self.level(wires[position], port, value, budget) if position < len(wires) else 0

        if kind == "$not":
            return _invert(at("A"))
        if kind in ("$logic_not", "$reduce_or", "$reduce_bool", "$reduce_and"):
            if position:
                return 0
            result = _all(bits("A")) if kind == "$reduce_and" else _any(bits("A"))
            return _invert(result) if kind == "$logic_not" else result
        if kind == "$and":
            return _all([at("A"), at("B")])
        if kind == "$or":
            return _any([at("A"), at("B")])
        if kind in ("$logic_and", "$logic_or") and not position:
            sides = [_any(bits("A")), _any(bits("B"))]
            return _all(sides) if kind == "$logic_and" else _any(sides)
        if kind == "$mux":
            select = self.level(pins["S"][0], port, value, budget)
            if select is not None:
                return at("B") if select else at("A")
            sides = [at("A"), at("B")]
            return sides[0] if sides[0] == sides[1] else None
        if kind in ("$eq", "$eqx", "$ne", "$nex") and not position:
            pairs = list(zip(bits("A"), bits("B"), strict=False))
            if any(a is not None and b is not None and a != b for a, b in pairs):
                equal: int | None = 0
            else:
                equal = None if any(a is None or b is None for a, b in pairs) else 1
            return equal if kind in ("$eq", "$eqx") else _invert(equal)
        return None

    def inputs_of(self, bit: Any) -> set[str]:
        """1-bit input ports in the combinational fan-in of ``bit``."""
        found: set[str] = set()
        seen: set[int] = set()
        stack = [bit]
        while stack and len(seen) < 2000:
            current = stack.pop()
            if isinstance(current, str) or current in seen:
                continue
            seen.add(current)
            if current in self.ports:
                found.add(self.ports[current][0])
            elif current in self.drivers:
                cell = self.drivers[current][0]
                if cell["type"][1:] not in _FLIP_FLOPS and not cell["type"].startswith("$mem"):
                    for pin, wires in cell["connections"].items():
                        if cell["port_directions"][pin] == "input":
                            stack.extend(wires)
        return found


def _invert(value: int | None) -> int | None:
    return None if value is None else 1 - value


def _any(values: Iterable[int | None]) -> int | None:
    values = list(values)
    return 1 if 1 in values else (None if None in values else 0)


def _all(values: Iterable[int | None]) -> int | None:
    values = list(values)
    return 0 if 0 in values else (None if None in values else 1)


def _parameter(cell: Mapping[str, Any], name: str) -> int:
    value = cell["parameters"].get(name, 0)
    return int(value, 2) if isinstance(value, str) else int(value)


def _latch_resets(net: _Netlist, cell: Mapping[str, Any]) -> list[tuple[str, int]]:
    """Input levels that open a latch and give all its data bits a known value.

    ``always @* if (rst) q = 0; else if (en) q = d;`` has no reset pin after synthesis.
    """
    pins = cell["connections"]
    active = _parameter(cell, "EN_POLARITY")
    return [
        (port, value)
        for port in sorted(net.inputs_of(pins["EN"][0]))
        for value in (0, 1)
        if net.level(pins["EN"][0], port, value, [2000]) == active
        and all(net.level(bit, port, value, [2000]) is not None for bit in pins["D"])
    ]


def analyze_cone(document: Mapping[str, Any]) -> Cone:
    """Find clocks, resets and uninitialized state in Yosys's ``write_json`` output."""
    top, module = next(iter(document["modules"].items()))
    inputs = {n: p["bits"] for n, p in module["ports"].items() if p["direction"] == "input"}
    net = _Netlist()
    for name, bits in inputs.items():
        if len(bits) == 1 and isinstance(bits[0], int):
            net.ports[bits[0]] = (name, 0)
    flops, memories, free = [], [], 0
    for cell in module["cells"].values():
        kind = cell["type"]
        if kind[1:] in _FLIP_FLOPS:
            flops.append(cell)
        elif kind.startswith("$mem"):
            memories.append(cell)
        elif kind == "$anyseq":
            free += 1
        for pin, wires in cell["connections"].items():
            if cell["port_directions"][pin] == "output":
                for position, bit in enumerate(wires):
                    if isinstance(bit, int):
                        net.drivers[bit] = (cell, position)
    initialized = {
        bit
        for wire in module["netnames"].values()
        if "init" in wire["attributes"]
        for bit, value in zip(wire["bits"], reversed(str(wire["attributes"]["init"])), strict=False)
        if value in "01"
    }

    clocks: dict[tuple[Any, int], int] = {}
    unclocked = False
    for cell in flops:
        if "CLK" in cell["connections"]:
            key = (cell["connections"]["CLK"][0], _parameter(cell, "CLK_POLARITY"))
            clocks[key] = clocks.get(key, 0) + len(cell["connections"]["Q"])
        else:
            unclocked = True
    for cell in memories:
        for side in ("RD", "WR"):
            enabled = _parameter(cell, f"{side}_CLK_ENABLE")
            edges = _parameter(cell, f"{side}_CLK_POLARITY")
            for n, bit in enumerate(cell["connections"].get(f"{side}_CLK", [])):
                if enabled >> n & 1:
                    key = (bit, edges >> n & 1)
                    clocks[key] = clocks.get(key, 0) + 1
    direct = {net.ports[b][0]: count for (b, _), count in clocks.items() if b in net.ports}
    clock = max(direct, key=lambda name: direct[name]) if direct else None

    async_votes: dict[tuple[str, int], int] = {}
    sync_votes: dict[tuple[str, int], int] = {}
    unset = preset = 0
    for cell in flops:
        pins, width = cell["connections"], len(cell["connections"]["Q"])
        has_reset = False
        for pin, polarity, votes in (
            ("ARST", "ARST_POLARITY", async_votes),
            ("ALOAD", "ALOAD_POLARITY", async_votes),
            ("CLR", "CLR_POLARITY", async_votes),
            ("SRST", "SRST_POLARITY", sync_votes),
        ):
            if pin not in pins:
                continue
            active = _parameter(cell, polarity)
            for port in net.inputs_of(pins[pin][0]) - {clock}:
                for value in (0, 1):
                    if net.level(pins[pin][0], port, value, [2000]) == active:
                        votes[port, value] = votes.get((port, value), 0) + width
                        has_reset = True
        if not has_reset and cell["type"][1:] == "dlatch":
            for port, value in _latch_resets(net, cell):
                sync_votes[port, value] = sync_votes.get((port, value), 0) + width
                has_reset = True
        if not has_reset:
            known = sum(1 for bit in pins["Q"] if bit in initialized)
            preset += known
            unset += width - known
    total = sum(len(cell["connections"]["Q"]) for cell in flops)
    resets: dict[str, int] = {}
    for (port, value), _ in sorted(async_votes.items(), key=lambda kv: -kv[1]):
        resets.setdefault(port, value)
    ranked = sorted(sync_votes.items(), key=lambda kv: -kv[1])
    for (port, value), _ in ranked:
        if _RESET_NAME.search(port):
            resets.setdefault(port, value)
    if not resets and ranked and 2 * ranked[0][1] >= total:
        (port, value), _ = ranked[0]
        resets[port] = value
    memory_bits = sum(_parameter(c, "WIDTH") * _parameter(c, "SIZE") for c in memories)
    return Cone(
        top=top,
        inputs={name: len(bits) for name, bits in inputs.items()},
        clock=clock,
        other_clocks=tuple(sorted(set(direct) - {clock})),
        single_clock=len(clocks) <= 1 and not unclocked and (not clocks or clock is not None),
        resets=resets,
        state_bits=total + memory_bits,
        unset_bits=unset,
        preset_bits=preset,
        free_values=free,
    )


# --------------------------------------------------------------------------- concrete run
def harness(cone: Cone, n_hits: int, reset_cycles: int) -> str:
    """Verilog wrapper that resets the design and raises ``argus_fire`` on a hit after that.

    With one clock, a solver step is a clock cycle. Otherwise a step is half a cycle of the
    main clock, which rises in every odd step; data inputs change only while it is low, so
    each cycle has one input vector, and other clocks are free.
    """
    steps = reset_cycles * (1 if cone.single_clock else 2)
    ports = [f"input [{width - 1}:0] argus_in_{i}" for i, width in enumerate(cone.inputs.values())]
    pins = [f".\\{name} (argus_in_{i})" for i, name in enumerate(cone.inputs)]
    names = list(cone.inputs)
    code = [
        f"module {HARNESS}({', '.join(ports)});",
        f"  wire [{n_hits - 1}:0] hits;",
        "  reg [15:0] argus_step = 16'd0;",
        "  always @($global_clock) argus_step <= argus_step + 16'd1;",
        f"  wire in_reset = argus_step < 16'd{steps};",
        *(
            f"  always @* if (in_reset) assume (argus_in_{names.index(port)} == 1'b{value});"
            for port, value in cone.resets.items()
        ),
    ]
    if not cone.single_clock:
        if cone.clock is not None:
            code.append(
                f"  always @* assume (argus_in_{names.index(cone.clock)} == argus_step[0]);"
            )
        data = [
            f"argus_in_{i}"
            for i, name in enumerate(names)
            if name != cone.clock and name not in cone.other_clocks
        ]
        if data:
            width = sum(cone.inputs[n] for n in names if n not in (cone.clock, *cone.other_clocks))
            code += [
                f"  wire [{width - 1}:0] argus_data = {{{', '.join(data)}}};",
                f"  reg [{width - 1}:0] argus_held;",
                "  always @($global_clock) argus_held <= argus_data;",
                "  always @* if (argus_step[0]) assume (argus_data == argus_held);",
            ]
    code += [
        f"  \\{cone.top} dut ({', '.join([*pins, '.argus_hits(hits)'])});",
        "  (* keep *) wire argus_fire = !in_reset && |hits;",
        "  always @* cover (argus_fire);",
        "endmodule",
        "",
    ]
    return "\n".join(code)


def smt_script(cone: Cone, *, sby: bool = False) -> str:
    """Build the transition system of the harness around ``cone.il``.

    Registers and memories without reset or initial value start at 0, and undefined values
    are 0: one concrete power-up state, so a hit is a real trace and never an artefact of a
    freely chosen start state.

    Args:
        cone: the analyzed cone.
        sby: leave out the last step, for use as the ``[script]`` of a SymbiYosys job.
    """
    clocks = ["async2sync"] if cone.single_clock else ["clk2fflogic"]
    tail = [] if sby else ["dffunmap", "opt_clean", "write_smt2 -wires job.smt2"]
    return "\n".join(
        [
            "read_rtlil cone.il",
            "delete t:$anyseq",
            "read_verilog -formal -sv harness.v",
            f"hierarchy -top {HARNESS}",
            "proc",
            "flatten",
            "memory_map -rom-only",
            "memory_nordff",
            "setundef -undriven -zero",
            "setundef -zero -init -params",
            *clocks,
            "setundef -zero -init",
            "opt -keepdc",
            *tail,
            "",
        ]
    )
