// A state machine whose register name does not contain `state`, `fsm`, `cnt`, ...
module renamed(input clk, input rst, input go, input done, output busy);
  localparam IDLE = 2'd0, RUN = 2'd1, STOP = 2'd2;
  reg [1:0] foo, foo_n;
  reg [7:0] shadow;
  always @(posedge clk)
    if (rst) foo <= IDLE;
    else foo <= foo_n;
  always @(*)
    case (foo)
      IDLE: if (go) foo_n = RUN; else foo_n = IDLE;
      RUN: if (done) foo_n = STOP; else foo_n = RUN;
      default: foo_n = IDLE;
    endcase
  always @(posedge clk)
    if (go) shadow <= {shadow[6:0], done};
  assign busy = foo == RUN;
endmodule
