// Simulation-only code, x values, a memory, a latch and a second clock must not stop a check.
`define SECRET 8'hC3
module noisy(input clk, input clk2, input rst, input en, input [3:0] addr, input [7:0] d,
             output reg [7:0] q, output reg [7:0] held, output reg other);
  reg [7:0] mem [0:15];
  reg [7:0] mode;
  integer i;
  initial begin
    $display("start");
    $readmemh("missing.hex", mem);
    for (i = 0; i < 2; i = i + 1) mode = 8'd0;
  end
  always @(posedge clk) begin
    if (rst) q <= 8'd0;
    else begin
      mem[addr] <= d;
      q <= mem[addr];
      if (q == `SECRET) $display("hit %d", q);
    end
  end
  always @(*)
    if (en) held = d;
  always @(posedge clk2) begin
    case (addr)
      4'd1: other <= 1'b1;
      4'd2: other <= 1'b0;
      default: other <= 1'bx;
    endcase
  end
endmodule
