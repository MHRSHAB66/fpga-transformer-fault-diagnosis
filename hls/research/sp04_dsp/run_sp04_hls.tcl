# SP04 DSP study: C-simulation on the raw golden set (vote_k = 5) + C synthesis of one variant.
# Usage (from the build root): vitis_hls -f hls/research/sp04_dsp/run_sp04_hls.tcl <variant> <source.cpp> <export 0|1>
# Same flags, part, clock, testbench and golden vectors as the deployed V3 flow
# (hls/f1_int10_seq256/vitis/run_seq256_rawvote1024_verify_and_synth.tcl).
set here [file dirname [file normalize [info script]]]
set vitis [file normalize [file join $here .. .. f1_int10_seq256 vitis]]
set golden [file normalize [file join $vitis .. golden_raw1024_argmax]]
# vitis_hls also places its own arguments (-f <script>) in argv: use the last three
set args [lrange $argv end-2 end]
set variant [lindex $args 0]
set src [file normalize [file join $here [lindex $args 1]]]
set do_export [lindex $args 2]
set part "xc7z020clg400-1"
set clk 10
open_project -reset sp04_$variant
set_top transformer_top
add_files $src -cflags "-DHLS_USE_AP_INT -I$vitis"
add_files -tb [file join $vitis testbench_raw1024_vote.cpp] -cflags "-I$vitis"
add_files -tb $golden
open_solution -reset sol1 -flow_target vivado
set_part $part
create_clock -period $clk -name default
csim_design -O -argv "$golden 5"
csynth_design
if {$do_export} { export_design -format ip_catalog }
exit
