module hier_leaf(clk, a, c, y);
  input clk;
  input [7:0] a;
  output c;
  output [7:0] y;
  assign {c, y} = a + 9'd 1;
endmodule
