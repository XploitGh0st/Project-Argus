module shifter (
    input  wire       clk,
    input  wire       load,
    input  wire [3:0] data,
    output reg        serial,
    output reg        busy
);
    reg [3:0] bits;
    reg [1:0] left;
    always @(posedge clk) begin
        if (load && !busy) begin
            bits <= data;
            left <= 2'd3;
            busy <= 1'b1;
        end else if (busy) begin
            serial <= bits[3];
            bits   <= {bits[2:0], 1'b0};
            left   <= left - 2'd1;
            busy   <= left != 2'd0;
        end
    end
endmodule
