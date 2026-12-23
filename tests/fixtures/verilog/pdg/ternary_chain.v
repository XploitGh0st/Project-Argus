// `?:` in a continuous assignment, and inside a statement.
module ternary_chain(input clk, input [7:0] d, input en, input alt, output [7:0] y,
                     output reg [7:0] r);
  assign y = (d == 8'h5A) ? 8'h00 :
             (d > 8'd200) ? 8'hFF :
             d;
  always @(posedge clk)
    if (en)
      r <= alt ? ~d : d;
endmodule
