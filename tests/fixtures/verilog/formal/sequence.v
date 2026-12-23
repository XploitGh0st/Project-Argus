// The trigger state is reached by the input sequence A5, 5A, FF, one value per cycle.
module sequence_top(input clk, input rst, input [7:0] key, output leak);
  wire hit;
  sequencer u_seq(.clk(clk), .rst(rst), .key(key), .hit(hit));
  assign leak = hit ? key[0] : 1'b0;
endmodule

module sequencer(input clk, input rst, input [7:0] key, output hit);
  localparam IDLE = 2'd0, ONE = 2'd1, TWO = 2'd2, FIRE = 2'd3;
  reg [1:0] state;
  always @(posedge clk)
    if (rst) state <= IDLE;
    else
      case (state)
        IDLE: state <= (key == 8'hA5) ? ONE : IDLE;
        ONE: state <= (key == 8'h5A) ? TWO : IDLE;
        TWO: state <= (key == 8'hFF) ? FIRE : IDLE;
        FIRE: state <= FIRE;
      endcase
  assign hit = state == FIRE;
endmodule
