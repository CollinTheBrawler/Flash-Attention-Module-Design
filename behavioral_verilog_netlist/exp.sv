module exp #(
    parameter DATA_WIDTH = 16
)(
    input  wire signed [DATA_WIDTH-1:0] x_in,
    output wire signed [DATA_WIDTH-1:0] exp_out
);

    localparam signed [15:0] LOG2E = 16'd369;

    wire signed [31:0] y_full = x_in * LOG2E;
    wire signed [15:0] y_q8_8 = y_full[23:8];

    wire signed [7:0] int_part  = y_q8_8[15:8];
    wire        [7:0] frac_part = y_q8_8[7:0];
    wire        [3:0] lut_idx   = frac_part[7:4];

    logic [8:0] pow2_frac;

    always_comb begin
        case (lut_idx)
            4'd0 : pow2_frac = 9'd256;
            4'd1 : pow2_frac = 9'd267;
            4'd2 : pow2_frac = 9'd279;
            4'd3 : pow2_frac = 9'd292;
            4'd4 : pow2_frac = 9'd304;
            4'd5 : pow2_frac = 9'd318;
            4'd6 : pow2_frac = 9'd332;
            4'd7 : pow2_frac = 9'd347;
            4'd8 : pow2_frac = 9'd362;
            4'd9 : pow2_frac = 9'd378;
            4'd10: pow2_frac = 9'd395;
            4'd11: pow2_frac = 9'd412;
            4'd12: pow2_frac = 9'd431;
            4'd13: pow2_frac = 9'd450;
            4'd14: pow2_frac = 9'd470;
            4'd15: pow2_frac = 9'd490;
            default: pow2_frac = 9'd256;
        endcase
    end

    wire signed [7:0] int_clamped =
        (int_part < -8) ? -8 :
        (int_part >  0) ?  0 :
                          int_part;

    wire [3:0] shift_amt = -int_clamped[3:0];

    wire [15:0] lut_ext = {7'b0, pow2_frac};

    assign exp_out = lut_ext >> shift_amt;

endmodule