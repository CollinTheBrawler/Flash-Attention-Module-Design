// =============================================================================
// matmul_unit.sv
// Interface-compatible folded-column matrix multiplication unit.
// =============================================================================

module matmul_unit #(
    parameter integer ROWS          = 4,
    parameter integer INNER         = 4,
    parameter integer COLS          = 8,
    parameter integer DATA_W        = 16,
    parameter integer ACC_W         = 36,
    parameter integer TRANSPOSE_B   = 1,
    parameter integer MAX_PHYS_COLS = 8
)(
    input  wire                           clk,
    input  wire                           rst_n,
    input  wire                           start,
    output reg                            done,

    input  wire signed [DATA_W-1:0]       A [0:ROWS-1][0:INNER-1],
    input  wire signed [DATA_W-1:0]       B [0:COLS-1][0:INNER-1],

    output reg  signed [ACC_W-1:0]        result [0:ROWS-1][0:COLS-1]
);

    localparam integer FRAC_W    = 8;
    localparam integer RAW_ACC_W = ACC_W + FRAC_W;

    // Physical array width. This is the main optimization knob.
    localparam integer PHYS_COLS = (COLS < MAX_PHYS_COLS) ? COLS : MAX_PHYS_COLS;

    // Number of physical passes needed to cover all logical output columns.
    localparam integer NUM_PASSES = (COLS + PHYS_COLS - 1) / PHYS_COLS;

    // Last useful multiply arrives at PE(ROWS-1, PHYS_COLS-1) for k=INNER-1
    // within one physical pass.
    localparam integer LAST_CYCLE = INNER + ROWS + PHYS_COLS - 3;
    localparam integer CNT_W      = (LAST_CYCLE <= 0) ? 1 : $clog2(LAST_CYCLE + 2);
    localparam integer PASS_W     = (NUM_PASSES <= 1) ? 1 : $clog2(NUM_PASSES);

    localparam [2:0]
        S_IDLE    = 3'd0,
        S_RUN     = 3'd1,
        S_CAPTURE = 3'd2,
        S_CLEAR   = 3'd3,
        S_DONE    = 3'd4;

    reg [2:0] state;
    reg [CNT_W-1:0] cycle_cnt;
    reg [PASS_W-1:0] pass_idx;

    wire clear_array;
    wire array_en;

    // Clear PEs when a new matmul starts, and also between folded passes.
    assign clear_array = ((state == S_IDLE) && start) || (state == S_CLEAR);
    assign array_en    = (state == S_RUN);

    // -------------------------------------------------------------------------
    // Edge injection signals.
    //
    // A[row][k] enters from the left at time k + row.
    // B[col][k] enters from the top at time k + physical_col.
    // For folded passes, physical_col maps to logical_col:
    //     logical_col = pass_idx * PHYS_COLS + physical_col
    // -------------------------------------------------------------------------
    reg signed [DATA_W-1:0] a_feed       [0:ROWS-1];
    reg signed [DATA_W-1:0] b_feed       [0:PHYS_COLS-1];
    reg                     a_feed_valid [0:ROWS-1];
    reg                     b_feed_valid [0:PHYS_COLS-1];

    integer fi;
    integer fj;
    integer kk;
    integer t_int;
    integer logical_col;

    always @(*) begin
        t_int = cycle_cnt;

        for (fi = 0; fi < ROWS; fi = fi + 1) begin
            a_feed[fi]       = {DATA_W{1'b0}};
            a_feed_valid[fi] = 1'b0;

            kk = t_int - fi;
            if ((state == S_RUN) && (kk >= 0) && (kk < INNER)) begin
                a_feed[fi]       = A[fi][kk];
                a_feed_valid[fi] = 1'b1;
            end
        end

        for (fj = 0; fj < PHYS_COLS; fj = fj + 1) begin
            b_feed[fj]       = {DATA_W{1'b0}};
            b_feed_valid[fj] = 1'b0;

            kk = t_int - fj;
            logical_col = (pass_idx * PHYS_COLS) + fj;

            if ((state == S_RUN) &&
                (logical_col < COLS) &&
                (kk >= 0) &&
                (kk < INNER)) begin
                // B is stored as B[output_column][inner_index].
                b_feed[fj]       = B[logical_col][kk];
                b_feed_valid[fj] = 1'b1;
            end
        end
    end

    // -------------------------------------------------------------------------
    // Physical systolic PE grid.
    // -------------------------------------------------------------------------
    wire signed [DATA_W-1:0]    a_pipe       [0:ROWS-1][0:PHYS_COLS-1];
    wire signed [DATA_W-1:0]    b_pipe       [0:ROWS-1][0:PHYS_COLS-1];
    wire                        a_valid_pipe [0:ROWS-1][0:PHYS_COLS-1];
    wire                        b_valid_pipe [0:ROWS-1][0:PHYS_COLS-1];
    wire signed [RAW_ACC_W-1:0] psum         [0:ROWS-1][0:PHYS_COLS-1];

    genvar gr;
    genvar gc;

    generate
        for (gr = 0; gr < ROWS; gr = gr + 1) begin : GEN_ROW
            for (gc = 0; gc < PHYS_COLS; gc = gc + 1) begin : GEN_COL

                wire signed [DATA_W-1:0] pe_a_in;
                wire signed [DATA_W-1:0] pe_b_in;
                wire                      pe_a_valid_in;
                wire                      pe_b_valid_in;

                if (gc == 0) begin : GEN_A_FROM_LEFT_EDGE
                    assign pe_a_in       = a_feed[gr];
                    assign pe_a_valid_in = a_feed_valid[gr];
                end else begin : GEN_A_FROM_LEFT_NEIGHBOR
                    assign pe_a_in       = a_pipe[gr][gc-1];
                    assign pe_a_valid_in = a_valid_pipe[gr][gc-1];
                end

                if (gr == 0) begin : GEN_B_FROM_TOP_EDGE
                    assign pe_b_in       = b_feed[gc];
                    assign pe_b_valid_in = b_feed_valid[gc];
                end else begin : GEN_B_FROM_TOP_NEIGHBOR
                    assign pe_b_in       = b_pipe[gr-1][gc];
                    assign pe_b_valid_in = b_valid_pipe[gr-1][gc];
                end

                systolic_pe #(
                    .DATA_W   (DATA_W),
                    .RAW_ACC_W(RAW_ACC_W)
                ) u_pe (
                    .clk         (clk),
                    .rst_n       (rst_n),
                    .clear       (clear_array),
                    .en          (array_en),

                    .a_in        (pe_a_in),
                    .b_in        (pe_b_in),
                    .a_valid_in  (pe_a_valid_in),
                    .b_valid_in  (pe_b_valid_in),

                    .a_out       (a_pipe[gr][gc]),
                    .b_out       (b_pipe[gr][gc]),
                    .a_valid_out (a_valid_pipe[gr][gc]),
                    .b_valid_out (b_valid_pipe[gr][gc]),

                    .psum        (psum[gr][gc])
                );

            end
        end
    endgenerate

    // -------------------------------------------------------------------------
    // Stable output capture.
    // Each folded pass writes one physical column group into the full logical
    // result[ROWS][COLS] array.
    // -------------------------------------------------------------------------
    integer ri;
    integer rj;
    integer capture_col;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (ri = 0; ri < ROWS; ri = ri + 1) begin
                for (rj = 0; rj < COLS; rj = rj + 1) begin
                    result[ri][rj] <= {ACC_W{1'b0}};
                end
            end
        end else if (state == S_CAPTURE) begin
            for (ri = 0; ri < ROWS; ri = ri + 1) begin
                for (rj = 0; rj < PHYS_COLS; rj = rj + 1) begin
                    capture_col = (pass_idx * PHYS_COLS) + rj;
                    if (capture_col < COLS) begin
                        result[ri][capture_col] <= psum[ri][rj] >>> FRAC_W;
                    end
                end
            end
        end
    end

`ifdef DEBUG_MATMUL
    always @(posedge clk) begin
        if (state == S_CAPTURE) begin
            $display("[DEBUG MATMUL] time=%0t ROWS=%0d INNER=%0d COLS=%0d PHYS_COLS=%0d pass=%0d/%0d psum00=%0d result00_next=%0d",
                     $time, ROWS, INNER, COLS, PHYS_COLS, pass_idx, NUM_PASSES,
                     psum[0][0], psum[0][0] >>> FRAC_W);
        end
    end
`endif

    // -------------------------------------------------------------------------
    // Folded-pass controller.
    // -------------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state     <= S_IDLE;
            cycle_cnt <= {CNT_W{1'b0}};
            pass_idx  <= {PASS_W{1'b0}};
            done      <= 1'b0;
        end else begin
            done <= 1'b0;

            case (state)
                S_IDLE: begin
                    cycle_cnt <= {CNT_W{1'b0}};
                    pass_idx  <= {PASS_W{1'b0}};
                    if (start) begin
                        state <= S_RUN;
                    end
                end

                S_RUN: begin
                    if (cycle_cnt == LAST_CYCLE[CNT_W-1:0]) begin
                        state <= S_CAPTURE;
                    end else begin
                        cycle_cnt <= cycle_cnt + 1'b1;
                    end
                end

                S_CAPTURE: begin
                    cycle_cnt <= {CNT_W{1'b0}};
                    if (pass_idx == NUM_PASSES - 1) begin
                        state <= S_DONE;
                    end else begin
                        pass_idx <= pass_idx + 1'b1;
                        state    <= S_CLEAR;
                    end
                end

                S_CLEAR: begin
                    cycle_cnt <= {CNT_W{1'b0}};
                    state     <= S_RUN;
                end

                S_DONE: begin
                    done      <= 1'b1;
                    cycle_cnt <= {CNT_W{1'b0}};
                    pass_idx  <= {PASS_W{1'b0}};
                    state     <= S_IDLE;
                end

                default: begin
                    state     <= S_IDLE;
                    cycle_cnt <= {CNT_W{1'b0}};
                    pass_idx  <= {PASS_W{1'b0}};
                    done      <= 1'b0;
                end
            endcase
        end
    end

endmodule
