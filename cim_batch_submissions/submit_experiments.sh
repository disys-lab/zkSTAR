#!/bin/bash
[[ "$1" == "P1_all" || "$1" == "ps_attack" ]] || { echo "usage: $0 P1_all|ps_attack"; exit 1; }
study_case=$1
#sbatch $study_case/cc_scale12/2.sbatch
#sbatch $study_case/cc_scale12/8.sbatch
#sbatch $study_case/cc_scale12/16.sbatch
#sbatch $study_case/cc_scale12/32.sbatch
#
#sbatch $study_case/dval_scale8/2.sbatch
#sbatch $study_case/dval_scale8/4.sbatch
#sbatch $study_case/dval_scale8/8.sbatch
#sbatch $study_case/dval_scale8/16.sbatch
#sbatch $study_case/dval_scale8/32.sbatch
#sbatch $study_case/dval_scale8/64.sbatch
#sbatch $study_case/dval_scale10/2.sbatch
#sbatch $study_case/dval_scale10/4.sbatch
#sbatch $study_case/dval_scale10/8.sbatch
#sbatch $study_case/dval_scale10/16.sbatch
#sbatch $study_case/dval_scale10/32.sbatch
#sbatch $study_case/dval_scale10/64.sbatch
#sbatch $study_case/dval_scale12/2.sbatch
#sbatch $study_case/dval_scale12/4.sbatch
#sbatch $study_case/dval_scale12/8.sbatch
#sbatch $study_case/dval_scale12/16.sbatch
#sbatch $study_case/dval_scale12/32.sbatch
#sbatch $study_case/dval_scale12/64.sbatch
sbatch $study_case/scale_DVAL1/8.sbatch
sbatch $study_case/scale_DVAL1/9.sbatch
sbatch $study_case/scale_DVAL1/10.sbatch
sbatch $study_case/scale_DVAL1/11.sbatch
sbatch $study_case/scale_DVAL1/12.sbatch
#sbatch $study_case/scale_DVAL8/8.sbatch
#sbatch $study_case/scale_DVAL8/9.sbatch
#sbatch $study_case/scale_DVAL8/10.sbatch
#sbatch $study_case/scale_DVAL8/11.sbatch
#sbatch $study_case/scale_DVAL8/12.sbatch
#sbatch $study_case/scale_DVAL16/8.sbatch
#sbatch $study_case/scale_DVAL16/9.sbatch
#sbatch $study_case/scale_DVAL16/10.sbatch
#sbatch $study_case/scale_DVAL16/11.sbatch
#sbatch $study_case/scale_DVAL16/12.sbatch