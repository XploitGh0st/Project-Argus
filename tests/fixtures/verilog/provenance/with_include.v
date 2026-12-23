`include "inc/defs.vh"
module with_include(input [`WIDTH-1:0] x, output [`WIDTH-1:0] z);
`include "inc/body.vh"
`ifdef NEVER
  assign z = 0;
`else
  assign z = m | 8'h80;
`endif
endmodule
