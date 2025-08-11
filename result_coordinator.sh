#!/bin/bash

dataset_list=("p1_five_dict" "ps_attack")
for dataset in "${dataset_list[@]}"; do

  python proving_time_consolidator.py $dataset \
         results/for_paper/$dataset/multirun/ plots/$dataset/

#  python facetplot_consolidator.py $dataset \
#         "D" "Test Statistic fixed PSF and Varying D" \
#         results/for_paper/$dataset/multirun/ plots/$dataset/ dval_scale
#
#  python facetplot_consolidator.py $dataset \
#         "PSF" "Test Statistic fixed D and Varying PSF" \
#         results/for_paper/$dataset/multirun/ plots/$dataset/ scale_DVAL

#  python cc_boxplot_svd.py results/for_paper/$dataset/multirun/cc_scale12 plots/$dataset/
#  python cc_boxplot_kcr.py $dataset results/for_paper/$dataset/multirun/cc_scale12 plots/$dataset/

#  python result_consolidator.py $dataset \
#         "DVAL" "Test Statistic for PSF=8" \
#         results/for_paper/$dataset/multirun/dval_scale8/ plots/$dataset/dval_scale8/ dval_scale8

#  python result_consolidator.py $dataset \
#         "DVAL" "Test Statistic for PSF=10" \
#         results/for_paper/$dataset/multirun/dval_scale10/ plots/$dataset/dval_scale10/ dval_scale10
#
#  python result_consolidator.py $dataset \
#         "DVAL" "Test Statistic for PSF=12" \
#         results/for_paper/$dataset/multirun/dval_scale12/ plots/$dataset/dval_scale12/ dval_scale12
##
#  python result_consolidator.py $dataset \
#         "Scale" "Test Statistic for D=1" \
#         results/for_paper/$dataset/multirun/scale_DVAL1/ plots/$dataset/scale_DVAL1/ scale_DVAL1
#
#  python result_consolidator.py $dataset \
#         "Scale" "Test Statistic for D=8" \
#         results/for_paper/$dataset/multirun/scale_DVAL8/ plots/$dataset/scale_DVAL8/ scale_DVAL8
##
#  python result_consolidator.py $dataset \
#         "Scale" "Test Statistic for D=16" \
#         results/for_paper/$dataset/multirun/scale_DVAL16/ plots/$dataset/scale_DVAL16/ scale_DVAL16
#

done


