run tb_flash_attention_top1.v for the pre-synthesis simulation on VCS;
run tb_flash_attention_top2.v for the post-synthesis simulation on VCS;

shortcut:
#pre-syn sim
vcs -sverilog -full64 -Mupdate -debug_access+all -kdb flash_attention_top.sv exp.sv softmax_unit.sv output_update.sv matmul_unit.sv systolic_pe.sv tb_flash_attention_top1.v

#post-syn sim
vcs -full64 -sverilog outputs/flash_attention_top.vg ../FlashAttention/FA_2/tb_flash_attention_top2.v /soft/ece_soft_2/TSMCHOME/Executable_Package/Collaterals/IP/stdcell/N16ADFP_StdCell/VERILOG/N16ADFP_StdCell.v +v2k +delay_mode_zero -debug_access+all -timescale=1ns/1ps
