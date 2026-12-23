`timescale 1ns / 1ps
// Trojan trigger: only in the infected design.
module trigger (input [3:0] count, output armed);

    assign armed = &count;
endmodule
