module hier_top(input clk, input [7:0] a, output [7:0] y);
  // `carry` is an implicit net; port 2 of u2 is left open
  hier_leaf u1 (clk, a, carry, y);
  hier_leaf u2 (clk, a, , ), u3 (.clk(clk), .a({a[3:0], a[7:4]}), .c(), .y());
endmodule
