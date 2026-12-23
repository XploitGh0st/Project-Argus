// A trigger that fires after a short count, together with an input value.
module shallow(input clk, input rst_n, input [7:0] data, output reg [7:0] q);
  parameter LIMIT = 4'd9;
  reg [3:0] count;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      count <= 4'd0;
      q <= 8'd0;
    end else begin
      count <= count + 4'd1;
      if (count == LIMIT && data == 8'h5A)
        q <= ~data;
      else
        q <= data;
    end
  end
endmodule
