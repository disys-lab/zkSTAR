extract_scale_dval() {
    s="$1"
    scale=$(echo "$s" | sed -n 's/.*[Ss][Cc][Aa][Ll][Ee]\([0-9][0-9]*\).*/\1/p')
    dval=$(echo "$s" | sed -n 's/.*[Dd][Vv][Aa][Ll]\([0-9][0-9]*\).*/\1/p')

    eval "ZKSNARK_SCALE='$scale'"
    eval "D_VAL='$dval'"
    echo $ZKSNARK_SCALE
    echo $D_VAL
}


extract_scale_dval "dval_scale12/DVAL16"
extract_scale_dval "scale_DVAL1/scale12"
extract_scale_dval "paritosh"