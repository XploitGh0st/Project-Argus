// The inner assignment depends on both conditions, directly only on the inner one.
module nested_if(input clk, input rst, input arm, input [3:0] key, output reg [3:0] q,
                 output reg seen);
  always @(posedge clk) begin
    if (rst)
      q <= 4'd0;
    else if (arm) begin
      seen <= 1'b1;
      if (key == 4'hA)
        q <= key;
    end
  end
endmodule
