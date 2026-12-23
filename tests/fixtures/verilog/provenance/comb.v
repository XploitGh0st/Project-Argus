module comb(a, b, s, y);
  input [3:0] a, b;
  input s;
  output [3:0] y;
  wire [3:0] t;
  assign t = a &
             b;
  assign y = s ? t
               : a ^ b;
endmodule
