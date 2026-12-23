`timescale 1ps / 1ps
`include "/other/place/params.vh"
module host (
    input clk, /* re-wrapped, re-indented
    and commented */
    input rst,
    input [7:0] d,
    output reg [7:0] q,
    output valid
);

    wire [7:0] next;
    reg enable;
    reg [3:0] count;

    assign next = d ^ 8'h0f;
    assign enable = d[0];
    assign valid = enable & ~armed;

    always @(posedge clk) begin
        if (rst) begin
            count <= 0;
        end
        else begin
            count <= count + 1;
        end
    end

    always @(posedge clk) begin
        if (rst) begin
            q <= 0;
        end
        else begin
            if (enable)
                if (count == 4'd9)
                    q <= 8'hFF;
                else
                    q <= next;
        end
    end

    trigger t0 (count, armed);
endmodule
