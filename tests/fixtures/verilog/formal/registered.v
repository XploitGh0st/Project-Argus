// The trigger is a registered copy of a comparison: `never` cannot fire, `rare` can.
module registered(input clk, input rst_n, input [7:0] d, output y, output z);
  reg [15:0] count;
  reg never, rare;
  always @(posedge clk or negedge rst_n)
    if (!rst_n) begin
      count <= 16'd0;
      never <= 1'b0;
      rare <= 1'b0;
    end else begin
      count <= count + 16'd1;
      never <= (count[3:0] == 4'd7) && (count[1:0] == 2'd2);
      rare <= (count == 16'hC0DE);
    end
  assign y = never ? d[0]
                   : d[1];
  assign z = rare ? d[2] : d[3];
endmodule
