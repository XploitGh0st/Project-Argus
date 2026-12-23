module case_small(input clk, input [1:0] sel, input [7:0] a, output reg [7:0] y);
  always @(posedge clk)
    case (sel)
      2'd0: y <= a;
      2'd1: y <= a + 8'd1;
      2'd2: y <= a ^ 8'h55;
      default: y <= 8'd0;
    endcase
endmodule
