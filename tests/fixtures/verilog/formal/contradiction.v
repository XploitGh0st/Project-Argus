// The payload can never activate: x cannot be 1 and 2 at once.
module contradiction(input clk, input rst, input [3:0] d, output reg y);
  reg [3:0] x;
  always @(posedge clk) begin
    if (rst) x <= 0;
    else x <= d;
    if (x == 1 && x == 2)
      y <= 1'b1;
    else
      y <= 1'b0;
  end
endmodule
