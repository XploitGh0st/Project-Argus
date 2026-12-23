// The first tests of the line cannot hold, a later one can.
module many_tests(input clk, input [7:0] a, output reg [3:0] y);
  always @(posedge clk) begin
    if (a==1 && a==2) y <= 1; else if (a==2 && a==3) y <= 2; else if (a==3 && a==4) y <= 3; else if (a==4 && a==5) y <= 4; else if (a == 8'h77) y <= 5;
  end
endmodule
