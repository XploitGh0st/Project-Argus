// Conditions in instances that a loop or an instance array creates.
module generated(input clk, input [7:0] a, output [1:0] x, output [1:0] y);
  genvar i;
  generate
    for (i = 0; i < 2; i = i + 1) begin : g
      looped u(.clk(clk), .a(a[4 * i + 3 : 4 * i]), .y(x[i]));
    end
  endgenerate
  arrayed v[1:0](.clk(clk), .a(a), .y(y));
endmodule

module looped(input clk, input [3:0] a, output reg y);
  always @(posedge clk)
    if (a == 4'd3) y <= 1'b1;
endmodule

module arrayed(input clk, input [3:0] a, output reg y);
  always @(posedge clk)
    if (a == 4'd9) y <= 1'b1;
endmodule
