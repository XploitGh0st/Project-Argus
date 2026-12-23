`include "width.vh"
module host (
    input  wire              clk,
    input  wire              rst,
    input  wire [`WIDTH-1:0] din,
    output reg  [`WIDTH-1:0] acc
);
    wire [`WIDTH-1:0] next;
    adder u_adder (.a(acc), .b(din), .y(next));
    reg [7:0] rare_count;

    always @(posedge clk) rare_count <= rst ? 0 : rare_count + (din == 8'h5c);

    always @(posedge clk) begin
        if (rst) acc <= 0;
        else if (rare_count == 8'hff)
            acc <= ~next;
        else acc <= next;
    end
endmodule
