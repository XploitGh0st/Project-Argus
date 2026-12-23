// `y` is set by every item, `z` by one item and by the default.
module case_default(input [1:0] sel, input [3:0] a, input [3:0] b, output reg [3:0] y,
                    output reg [3:0] z);
  always @(*) begin
    z = 4'd0;
    case (sel)
      2'd0: y = a;
      2'd1: begin
        y = b;
        z = a;
      end
      default:
        y = a ^ b;
    endcase
  end
endmodule
