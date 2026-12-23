// Released pins and buses can carry any value.
module tristate(input clk, input sda_o, input oe, input [7:0] o, inout sda, inout [7:0] io,
                output reg x, output reg y, output reg z);
  assign sda = sda_o ? 1'bz : 1'b0;
  assign io = oe ? o : 8'hzz;
  always @(posedge clk) begin
    if (sda) x <= 1'b1;
    if (io == 8'h55 && !oe) y <= 1'b1;
    if (oe && io != o) z <= 1'b1;
  end
endmodule
