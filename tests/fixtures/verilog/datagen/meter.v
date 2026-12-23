// A small meter: adds samples and reports when a limit is passed.
`define LIMIT 24'h100000
module meter #(parameter W = 24, parameter N = W / 8) (
    input  wire         clk, rst_n,
    input  wire         take,          // accept a sample
    input  wire [W-1:0] sample,
    output reg  [W-1:0] total,
    output reg          over,
    output wire [N:0]   lanes
);
  reg [W-1:0] last;
  reg [1:0]   state; /* idle, busy,
                        done */
  localparam IDLE = 2'd0, BUSY = 2'D1, DONE = 2'd2;

  assign lanes = {take, last[W-1], last[8 +: 2]};

  always @(posedge clk or negedge rst_n)
    if (!rst_n) begin
      total <= 0; last <= 'h0;
      state <= IDLE;
    end else begin
      last <= sample;
      case (state)
        IDLE: if (take) state <= BUSY;
        BUSY: begin total <= total + sample; state <= DONE; end
        default: state <= take ? BUSY : IDLE;
      endcase
    end

  always @(*) over = total > `LIMIT;
endmodule
