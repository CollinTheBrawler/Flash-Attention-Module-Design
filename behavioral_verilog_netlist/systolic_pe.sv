// =============================================================================
// systolic_pe.sv
//
// Signed Q8.8 processing element used by systolic-array experiments.
// This module is kept standalone so it can be used by a later wavefront version
// of matmul_unit.sv. The refined version fixes the two common PE problems that
// create least-significant-bit and sign errors:
//   1. product sign-extension is explicit;
//   2. psum is held stable whenever en is low, instead of being accidentally
//      cleared by upstream valid bubbles.
// =============================================================================

module systolic_pe #(
    parameter integer DATA_W    = 16,
    parameter integer RAW_ACC_W = 44
)(
    input  wire                         clk,
    input  wire                         rst_n,
    input  wire                         clear,
    input  wire                         en,

    input  wire signed [DATA_W-1:0]     a_in,
    input  wire signed [DATA_W-1:0]     b_in,
    input  wire                         a_valid_in,
    input  wire                         b_valid_in,

    output reg  signed [DATA_W-1:0]     a_out,
    output reg  signed [DATA_W-1:0]     b_out,
    output reg                          a_valid_out,
    output reg                          b_valid_out,

    output reg  signed [RAW_ACC_W-1:0]  psum
);

    localparam integer MUL_W = 2 * DATA_W;

    wire signed [MUL_W-1:0] product_raw;
    wire signed [RAW_ACC_W-1:0] product_ext;
    wire mac_valid;

    assign product_raw = $signed(a_in) * $signed(b_in);
    assign product_ext = {{(RAW_ACC_W-MUL_W){product_raw[MUL_W-1]}}, product_raw};
    assign mac_valid   = a_valid_in & b_valid_in;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            a_out       <= {DATA_W{1'b0}};
            b_out       <= {DATA_W{1'b0}};
            a_valid_out <= 1'b0;
            b_valid_out <= 1'b0;
            psum        <= {RAW_ACC_W{1'b0}};
        end else if (clear) begin
            a_out       <= {DATA_W{1'b0}};
            b_out       <= {DATA_W{1'b0}};
            a_valid_out <= 1'b0;
            b_valid_out <= 1'b0;
            psum        <= {RAW_ACC_W{1'b0}};
        end else if (en) begin
            a_out       <= a_in;
            b_out       <= b_in;
            a_valid_out <= a_valid_in;
            b_valid_out <= b_valid_in;

            if (mac_valid) begin
                psum <= psum + product_ext;
            end
        end
    end

endmodule
