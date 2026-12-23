// System functions after a colon, and tasks that have no hardware.
module system_calls(input clk, input signed [3:0] a, input [15:0] v, output reg hit, output [7:0] y);
  parameter LENGTH = 4;
  parameter W = LENGTH < 2 ? 3 : $clog2(LENGTH * 4 + 1);
  reg [W-1:0] level;
  assign y = v[0] ? 8'd0 : $signed(a);
  always @(posedge clk) begin
    level <= v[W-1:$clog2(1)];
    if (level == 5'd17) begin
      hit <= 1'b1;
      $display("hit %d; at %t", level, $time);
    end
    case (level)
      5'd1: $write("one");
      default: $strobe("other");
    endcase
  end
endmodule
