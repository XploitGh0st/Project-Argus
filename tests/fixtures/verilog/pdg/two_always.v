// Both blocks test `go`; the first `if (go)` must not be linked to `b`, nor the second to `a`.
module two_always(input clk, input go, input stop, input [3:0] d, output reg [3:0] a,
                  output reg [3:0] b);
  always @(posedge clk) begin
    if (go)
      a <= d;
  end
  always @(posedge clk) begin
    if (stop)
      b <= 4'd0;
    else if (go)
      b <= a;
  end
endmodule
