// The width of a case comparison is that of the widest item.
module case_width(input [7:0] a, input [7:0] b, input signed [3:0] s, output reg [2:0] y,
                  output reg [2:0] z, output reg [2:0] w, output reg [2:0] v);
  always @* begin
    case ((a + b) >> 1)
      8'h90: y = 3'd1;
      9'h100: y = 3'd2;
      default: y = 3'd0;
    endcase
    case (s)
      4'sd7: z = 3'd1;
      -8'sd1: z = 3'd2;
      8'd15: z = 3'd3;
      default: z = 3'd0;
    endcase
    casez (a + b)
      8'b1???_0001: w = 3'd1;
      10'h100: w = 3'd2;
      default: w = 3'd0;
    endcase
    casez (a)
      4'b1???: v = 3'd1;
      default: v = 3'd0;
    endcase
  end
endmodule
