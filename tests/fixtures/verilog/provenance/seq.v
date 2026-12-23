`timescale 1ns / 1ps
module seq #(parameter W = 4) (
  input clk,
  input rst_n,
  input [W-1:0] d,
  output reg [W-1:0] q
);
  `define INC 4'd1 + \
              4'd2
  always @(posedge clk or negedge rst_n)
    if (!rst_n)
      q <= 0;
    else
      q <= d + `INC;
endmodule
