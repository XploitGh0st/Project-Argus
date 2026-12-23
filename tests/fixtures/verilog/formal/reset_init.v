// FPGA style: registers with a reset and a start value.
module reset_init(input clk, input rst, input go, output reg deep, output reg start, output reg no,
                  output reg late);
  reg [15:0] count = 16'd0;
  reg armed = 1'b1;
  reg never = 1'b0;
  always @(posedge clk) begin
    if (rst) count <= 16'd0;
    else count <= count + 16'd1;
    if (rst) armed <= 1'b0;
    else armed <= 1'b0;
    if (count == 16'd5)
      deep <= go;
    if (armed)
      start <= go;
    if (count[3:0] == 4'd1 && count[1:0] == 2'd2)
      no <= go;
    if (rst) never <= 1'b0;
    else never <= count[3:0] == 4'd1 && count[1:0] == 2'd2 && go;
    if (never)
      late <= go;
  end
endmodule
