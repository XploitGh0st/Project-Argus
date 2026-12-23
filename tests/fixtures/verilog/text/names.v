// Synthetic fixture for argus.text: names, comments and strings that must not survive.
`timescale 1 ns / 1ps
`include "secret_defs.vh"
`define FIRE_AT(value) (value == 8'h a5)
`default_nettype none

module Backdoor #(parameter WIDTH = 8) (
    input  wire             clk,
    input  wire [WIDTH-1:0] data,   // attacker controlled
    output reg  [7:0]       \leak+out
);
  (* keep = "backdoor" *) wire Trigger = &data & ~|data[3:0];
  /* the payload
     starts here */
  reg [7:0] count_q;
  always @(posedge clk or negedge \Trigger ) begin : payload_block
    if (`FIRE_AT(data)) count_q <= {count_q[6:0], 1'b1};
    else case (count_q)
      8'h00, 8'h01: \leak+out <= #1 count_q[4 +: 4] ? 1.5e3 : -1;
      default: ;
    endcase
  end
  initial begin
    $display("backdoor \
armed %d", count_q);
    $evil_task(count_q);
    #10 u_sub.state[3].hidden = $random;
  end
  TscUnit u_sub (.clk(clk), .d(\data ), .unused());
endmodule module TscUnit (input clk, input [7:0] d, output unused);
	assign unused = ^d;   endmodule
`ifdef HIDDEN_FEATURE
wire é_antenna;
`endif
