open_checkpoint {G:/aut/project/fpga_fault_diagnosis/tmp/vvote/vvote.runs/impl_1/design_1_wrapper_routed.dcp}
report_utilization -hierarchical -hierarchical_depth 14 -file {C:/Users/mine_pc/AppData/Local/Temp/claude/g--aut-project-fpga-fault-diagnosis/4ec0551d-0097-4c16-99fc-043f3a75763b/scratchpad/sp04/v3_routed_hier_util.rpt}
set f [open {C:/Users/mine_pc/AppData/Local/Temp/claude/g--aut-project-fpga-fault-diagnosis/4ec0551d-0097-4c16-99fc-043f3a75763b/scratchpad/sp04/v3_dsp_cells.txt} w]
foreach c [get_cells -hier -filter {REF_NAME == DSP48E1}] { puts $f $c }
close $f
report_timing -max_paths 30 -nworst 1 -delay_type max -file {C:/Users/mine_pc/AppData/Local/Temp/claude/g--aut-project-fpga-fault-diagnosis/4ec0551d-0097-4c16-99fc-043f3a75763b/scratchpad/sp04/v3_worst_setup_paths.rpt}
report_timing_summary -file {C:/Users/mine_pc/AppData/Local/Temp/claude/g--aut-project-fpga-fault-diagnosis/4ec0551d-0097-4c16-99fc-043f3a75763b/scratchpad/sp04/v3_timing_summary.rpt}
exit
