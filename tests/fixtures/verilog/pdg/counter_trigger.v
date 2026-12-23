// A time bomb: a counter reaches a value and flips the output.
module counter_trigger(input clk, input rst, input [7:0] d, output reg [7:0] q);
  reg [15:0] ticks;
  wire fire;
  always @(posedge clk)
    if (rst) ticks <= 16'd0;
    else ticks <= ticks + 16'd1;
  assign fire = (ticks == 16'hBEEF);
  always @(posedge clk)
    if (fire)
      q <= ~d;
    else
      q <= d;
endmodule
