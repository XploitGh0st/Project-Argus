// Clean design for the label tests.
`timescale 1ns / 1ps
`include "defs/params.vh"
module host (
    input clk,
    input rst,
    input [7:0] d,
    output [7:0] q,
    output valid
);
    reg [7:0] q;
    wire enable;
    wire [7:0] next;

    assign enable = d[0];
    assign next = d ^ 8'h0F;
    assign valid = enable;

    always @(posedge clk) begin
        if (rst) begin
            q <= 0;
        end
        else begin
            if (enable) q <= next;
        end
    end
endmodule
