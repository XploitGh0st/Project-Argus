// Two instances of one module; only u_wide can ever reach a sum of 3.
module instances(input clk, input rst, input [1:0] a, output x, output y);
  cell_sum u_narrow(.clk(clk), .rst(rst), .a({1'b0, a[0]}), .hit(x));
  cell_sum u_wide(.clk(clk), .rst(rst), .a(a), .hit(y));
endmodule

module cell_sum(input clk, input rst, input [1:0] a, output hit);
  reg [1:0] sum;
  always @(posedge clk)
    if (rst) sum <= 0;
    else sum <= a;
  assign hit = (sum == 2'd3);
endmodule
