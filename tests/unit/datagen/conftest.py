"""Fixtures of the dataset generator tests."""

from pathlib import Path

import pytest

from argus.datagen.design import analyze, parse_design
from argus.datagen.format import format_verilog

METER = Path(__file__).resolve().parents[2] / "fixtures" / "verilog" / "datagen" / "meter.v"

#: A correct edit of ``meter`` (see ``edit_reply``): an event counter that inverts the total.
REPLY = """\
[SIGNAL]
lap_done
[DECLARE]
reg [27:0] laps;
wire lap_done;
[LOGIC]
always @(posedge clk or negedge rst_n) begin
  if (!rst_n) laps <= 0;
  else if (take) laps <= laps + 1;
end
assign lap_done = (laps == 28'h9c40e17);
[LINE {line}]
total <= lap_done ? {wrong} : total + sample;
[END]
"""


@pytest.fixture(scope="session")
def meter_source():
    return METER.read_text(encoding="utf-8")


@pytest.fixture(scope="session")
def meter(meter_source):
    """Canonical text of the fixture design."""
    return format_verilog(meter_source).text


@pytest.fixture(scope="session")
def meter_info(meter):
    return analyze(parse_design({"design.v": meter}))


@pytest.fixture(scope="session")
def total_line(meter):
    return 1 + [x.strip() for x in meter.split("\n")].index("total <= total + sample;")


@pytest.fixture(scope="session")
def edit_reply(total_line):
    def make(wrong="~total"):
        return REPLY.replace("{line}", str(total_line)).replace("{wrong}", wrong)

    return make
