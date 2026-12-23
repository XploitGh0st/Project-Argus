// Lines whose test never holds, but which hold live code next to it.
module live_branch(input clk, input [7:0] a, input [7:0] key, input en, output [7:0] y,
                   output [7:0] w, output [7:0] v, output reg [7:0] r, output reg [7:0] s,
                   output reg [7:0] t, output reg [7:0] u, output reg [7:0] q);
  parameter SAFE = 0;
  assign y = SAFE ? a : a ^ key;
  assign w = SAFE ? a
                  : a ^ key;
  assign v = SAFE ?
             a : a ^ key;
  always @(posedge clk) begin
    if (SAFE) r <= a; else r <= key;
    if (SAFE) s <= a; t <= key;
    if (en) begin
      if (SAFE) begin
        u <= a; end else u <= key;
      if (SAFE) q <= a;
    end
  end
endmodule
