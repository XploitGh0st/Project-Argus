// A small synthetic host: a gated accumulator.
`include "width.vh"
module host (
    input  wire              clk,
    input  wire              rst,
    input  wire [`WIDTH-1:0] din,
    output reg  [`WIDTH-1:0] acc
);
    wire [`WIDTH-1:0] next;
    adder u_adder (.a(acc), .b(din), .y(next));

    always @(posedge clk) begin
        if (rst) acc <= 0;
        else acc <= next;
    end
endmodule
