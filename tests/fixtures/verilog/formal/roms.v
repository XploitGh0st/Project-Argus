// Memories whose content is unknown to the check, and one that is fully known.
module roms(input clk, input [3:0] a, output reg [3:0] hit, output reg none);
  reg [7:0] rom [0:15];
  reg [7:0] filled [0:15];
  reg [7:0] table_x, table_known;
  integer i;
  initial begin
    $readmemh("rom.hex", rom);
    for (i = 0; i < 16; i = i + 1) filled[i] = 8'h00;
    $readmemh("filled.hex", filled);
  end
  wire [7:0] d = rom[a];
  always @* begin
    case (a)
      4'd0: table_x = 8'h10;
      4'd1: table_x = 8'h11;
      4'd2: table_x = 8'h12;
      4'd3: table_x = 8'h13;
      4'd4: table_x = 8'h14;
      4'd5: table_x = 8'h15;
      4'd6: table_x = 8'h16;
      4'd7: table_x = 8'h17;
      4'd8: table_x = 8'h18;
      default: table_x = 8'hxx;
    endcase
    case (a)
      4'd0: table_known = 8'h20;
      4'd1: table_known = 8'h21;
      4'd2: table_known = 8'h22;
      4'd3: table_known = 8'h23;
      4'd4: table_known = 8'h24;
      4'd5: table_known = 8'h25;
      4'd6: table_known = 8'h26;
      4'd7: table_known = 8'h27;
      4'd8: table_known = 8'h28;
      default: table_known = 8'h00;
    endcase
  end
  always @(posedge clk) begin
    if (d == 8'hA5) hit[0] <= 1'b1;
    if (rom[a] == 8'h5A) hit[1] <= 1'b1;
    if (filled[a] == 8'h5A) hit[2] <= 1'b1;
    if (table_x == 8'hA5) hit[3] <= 1'b1;
    if (table_known == 8'hA5) none <= 1'b1;
  end
endmodule
