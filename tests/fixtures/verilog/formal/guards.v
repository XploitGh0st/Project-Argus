module guards(input clk, input rst, input [7:0] a, input b, input c, output reg [7:0] y,
              output w, output z);
  integer i;
  reg [7:0] t;
  function pick;
    input [7:0] v;
    if (v == 8'd9) pick = 1'b1;
    else pick = 1'b0;
  endfunction
  always @(posedge clk) begin
    if (rst)
      y <= 8'd0;
    else if (a == 8'h7F)
      y <= ~a;
    else begin
      casez (a)
        8'b1???_0001:
          y <= 8'd1;
        8'd4, 8'd5: y <= 8'd2;
        default:
          y <= 8'd3;
      endcase
    end
    for (i = 0; i < 8; i = i + 1)
      if (i == 3) t[i] <= a[i];
  end
  assign w = b & ~c & (a[3:0] == 4'd2);
  assign z = (b ^ c) ? a[0]
                     : a[1];
  assign plain = a[2 +: 1] == 1'b1;
endmodule
