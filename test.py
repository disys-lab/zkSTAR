def forward16(self, h, P, delta_y, CPCT_cov, y, jac_fh, jac_Ch, Kt):
    """
    Forward pass with exactly 16 timesteps (EZKL-compatible)

    Args:
        h: Initial hidden state [1, 1, SD]
        P: Initial covariance matrix [1, SD, SD]
        delta_y: Initial residual [1, 1, is_r]
        CPCT_cov: Initial residual covariance [1, is_r, is_r]
        y: Observations for 16 timesteps [16, obs_dim]
        jac_fh: Jacobian fh for 16 timesteps [16, ...]
        jac_Ch: Jacobian Ch for 16 timesteps [16, ...]
        Kt: Kalman gain for 16 timesteps [16, ...]
    """

    # Initialize states
    h_current = h.clone()
    P_current = P.clone()
    delta_y_current = delta_y.reshape(1, 1, self.model.is_r)
    CPCT_cov_current = CPCT_cov.reshape(1, self.model.is_r, self.model.is_r)

    # === TIMESTEP 0 ===
    outputs_0 = self.model.forward(h_current,
                                   y[0:1, :, :],
                                   jac_fh[0:1, :, :].reshape(1, self.SD, self.SD),
                                   jac_Ch[0:1, :, :].reshape(1, self.MD, self.SD),
                                   P_current,
                                   Kt[0:1, :, :].reshape(1, self.MD, self.SD))
    h_current = outputs_0[0].reshape(1, 1, self.SD)
    delta_y_current = delta_y_current + outputs_0[2]
    CPCT_cov_current = CPCT_cov_current + outputs_0[5]
    P_current = outputs_0[6].reshape(1, self.SD, self.SD)
    KCR_status = outputs_0[7]

    # === TIMESTEP 1 ===
    outputs_1 = self.model.forward(h_current,
                                   y[1:2, :, :],
                                   jac_fh[1:2, :, :].reshape(1, self.SD, self.SD),
                                   jac_Ch[1:2, :, :].reshape(1, self.MD, self.SD),
                                   P_current,
                                   Kt[1:2, :, :].reshape(1, self.MD, self.SD))
    h_current = outputs_1[0].reshape(1, 1, self.SD)
    delta_y_current = delta_y_current + outputs_1[2]
    CPCT_cov_current = CPCT_cov_current + outputs_1[5]
    P_current = outputs_1[6].reshape(1, self.SD, self.SD)
    KCR_status = KCR_status * outputs_1[7]

    # === TIMESTEP 2 ===
    outputs_2 = self.model.forward(h_current,
                                   y[2:3, :, :],
                                   jac_fh[2:3, :, :].reshape(1, self.SD, self.SD),
                                   jac_Ch[2:3, :, :].reshape(1, self.MD, self.SD),
                                   P_current,
                                   Kt[2:3, :, :].reshape(1, self.MD, self.SD))
    h_current = outputs_2[0].reshape(1, 1, self.SD)
    delta_y_current = delta_y_current + outputs_2[2]
    CPCT_cov_current = CPCT_cov_current + outputs_2[5]
    P_current = outputs_2[6].reshape(1, self.SD, self.SD)
    KCR_status = KCR_status * outputs_2[7]

    # === TIMESTEP 3 ===
    outputs_3 = self.model.forward(h_current,
                                   y[3:4, :, :],
                                   jac_fh[3:4, :, :].reshape(1, self.SD, self.SD),
                                   jac_Ch[3:4, :, :].reshape(1, self.MD, self.SD),
                                   P_current,
                                   Kt[3:4, :, :].reshape(1, self.MD, self.SD))
    h_current = outputs_3[0].reshape(1, 1, self.SD)
    delta_y_current = delta_y_current + outputs_3[2]
    CPCT_cov_current = CPCT_cov_current + outputs_3[5]
    P_current = outputs_3[6].reshape(1, self.SD, self.SD)
    KCR_status = KCR_status * outputs_3[7]

    # === TIMESTEP 4 ===
    outputs_4 = self.model.forward(h_current,
                                   y[4:5, :, :],
                                   jac_fh[4:5, :, :].reshape(1, self.SD, self.SD),
                                   jac_Ch[4:5, :, :].reshape(1, self.MD, self.SD),
                                   P_current,
                                   Kt[4:5, :, :].reshape(1, self.MD, self.SD))
    h_current = outputs_4[0].reshape(1, 1, self.SD)
    delta_y_current = delta_y_current + outputs_4[2]
    CPCT_cov_current = CPCT_cov_current + outputs_4[5]
    P_current = outputs_4[6].reshape(1, self.SD, self.SD)
    KCR_status = KCR_status * outputs_4[7]

    # === TIMESTEP 5 ===
    outputs_5 = self.model.forward(h_current,
                                   y[5:6, :, :],
                                   jac_fh[5:6, :, :].reshape(1, self.SD, self.SD),
                                   jac_Ch[5:6, :, :].reshape(1, self.MD, self.SD),
                                   P_current,
                                   Kt[5:6, :, :].reshape(1, self.MD, self.SD))
    h_current = outputs_5[0].reshape(1, 1, self.SD)
    delta_y_current = delta_y_current + outputs_5[2]
    CPCT_cov_current = CPCT_cov_current + outputs_5[5]
    P_current = outputs_5[6].reshape(1, self.SD, self.SD)
    KCR_status = KCR_status * outputs_5[7]

    # === TIMESTEP 6 ===
    outputs_6 = self.model.forward(h_current,
                                   y[6:7, :, :],
                                   jac_fh[6:7, :, :].reshape(1, self.SD, self.SD),
                                   jac_Ch[6:7, :, :].reshape(1, self.MD, self.SD),
                                   P_current,
                                   Kt[6:7, :, :].reshape(1, self.MD, self.SD))
    h_current = outputs_6[0].reshape(1, 1, self.SD)
    delta_y_current = delta_y_current + outputs_6[2]
    CPCT_cov_current = CPCT_cov_current + outputs_6[5]
    P_current = outputs_6[6].reshape(1, self.SD, self.SD)
    KCR_status = KCR_status * outputs_6[7]

    # === TIMESTEP 7 ===
    outputs_7 = self.model.forward(h_current,
                                   y[7:8, :, :],
                                   jac_fh[7:8, :, :].reshape(1, self.SD, self.SD),
                                   jac_Ch[7:8, :, :].reshape(1, self.MD, self.SD),
                                   P_current,
                                   Kt[7:8, :, :].reshape(1, self.MD, self.SD))
    h_current = outputs_7[0].reshape(1, 1, self.SD)
    delta_y_current = delta_y_current + outputs_7[2]
    CPCT_cov_current = CPCT_cov_current + outputs_7[5]
    P_current = outputs_7[6].reshape(1, self.SD, self.SD)
    KCR_status = KCR_status * outputs_7[7]

    # === TIMESTEP 8 ===
    outputs_8 = self.model.forward(h_current,
                                   y[8:9, :, :],
                                   jac_fh[8:9, :, :].reshape(1, self.SD, self.SD),
                                   jac_Ch[8:9, :, :].reshape(1, self.MD, self.SD),
                                   P_current,
                                   Kt[8:9, :, :].reshape(1, self.MD, self.SD))
    h_current = outputs_8[0].reshape(1, 1, self.SD)
    delta_y_current = delta_y_current + outputs_8[2]
    CPCT_cov_current = CPCT_cov_current + outputs_8[5]
    P_current = outputs_8[6].reshape(1, self.SD, self.SD)
    KCR_status = KCR_status * outputs_8[7]

    # === TIMESTEP 9 ===
    outputs_9 = self.model.forward(h_current,
                                   y[9:10, :, :],
                                   jac_fh[9:10, :, :].reshape(1, self.SD, self.SD),
                                   jac_Ch[9:10, :, :].reshape(1, self.MD, self.SD),
                                   P_current,
                                   Kt[9:10, :, :].reshape(1, self.MD, self.SD))
    h_current = outputs_9[0].reshape(1, 1, self.SD)
    delta_y_current = delta_y_current + outputs_9[2]
    CPCT_cov_current = CPCT_cov_current + outputs_9[5]
    P_current = outputs_9[6].reshape(1, self.SD, self.SD)
    KCR_status = KCR_status * outputs_9[7]

    # === TIMESTEP 10 ===
    outputs_10 = self.model.forward(h_current,
                                    y[10:11, :, :],
                                    jac_fh[10:11, :, :].reshape(1, self.SD, self.SD),
                                    jac_Ch[10:11, :, :].reshape(1, self.MD, self.SD),
                                    P_current,
                                    Kt[10:11, :, :].reshape(1, self.MD, self.SD))
    h_current = outputs_10[0].reshape(1, 1, self.SD)
    delta_y_current = delta_y_current + outputs_10[2]
    CPCT_cov_current = CPCT_cov_current + outputs_10[5]
    P_current = outputs_10[6].reshape(1, self.SD, self.SD)
    KCR_status = KCR_status * outputs_10[7]

    # === TIMESTEP 11 ===
    outputs_11 = self.model.forward(h_current,
                                    y[11:12, :, :],
                                    jac_fh[11:12, :, :].reshape(1, self.SD, self.SD),
                                    jac_Ch[11:12, :, :].reshape(1, self.MD, self.SD),
                                    P_current,
                                    Kt[11:12, :, :].reshape(1, self.MD, self.SD))
    h_current = outputs_11[0].reshape(1, 1, self.SD)
    delta_y_current = delta_y_current + outputs_11[2]
    CPCT_cov_current = CPCT_cov_current + outputs_11[5]
    P_current = outputs_11[6].reshape(1, self.SD, self.SD)
    KCR_status = KCR_status * outputs_11[7]

    # === TIMESTEP 12 ===
    outputs_12 = self.model.forward(h_current,
                                    y[12:13, :, :],
                                    jac_fh[12:13, :, :].reshape(1, self.SD, self.SD),
                                    jac_Ch[12:13, :, :].reshape(1, self.MD, self.SD),
                                    P_current,
                                    Kt[12:13, :, :].reshape(1, self.MD, self.SD))
    h_current = outputs_12[0].reshape(1, 1, self.SD)
    delta_y_current = delta_y_current + outputs_12[2]
    CPCT_cov_current = CPCT_cov_current + outputs_12[5]
    P_current = outputs_12[6].reshape(1, self.SD, self.SD)
    KCR_status = KCR_status * outputs_12[7]

    # === TIMESTEP 13 ===
    outputs_13 = self.model.forward(h_current,
                                    y[13:14, :, :],
                                    jac_fh[13:14, :, :].reshape(1, self.SD, self.SD),
                                    jac_Ch[13:14, :, :].reshape(1, self.MD, self.SD),
                                    P_current,
                                    Kt[13:14, :, :].reshape(1, self.MD, self.SD))
    h_current = outputs_13[0].reshape(1, 1, self.SD)
    delta_y_current = delta_y_current + outputs_13[2]
    CPCT_cov_current = CPCT_cov_current + outputs_13[5]
    P_current = outputs_13[6].reshape(1, self.SD, self.SD)
    KCR_status = KCR_status * outputs_13[7]

    # === TIMESTEP 14 ===
    outputs_14 = self.model.forward(h_current,
                                    y[14:15, :, :],
                                    jac_fh[14:15, :, :].reshape(1, self.SD, self.SD),
                                    jac_Ch[14:15, :, :].reshape(1, self.MD, self.SD),
                                    P_current,
                                    Kt[14:15, :, :].reshape(1, self.MD, self.SD))
    h_current = outputs_14[0].reshape(1, 1, self.SD)
    delta_y_current = delta_y_current + outputs_14[2]
    CPCT_cov_current = CPCT_cov_current + outputs_14[5]
    P_current = outputs_14[6].reshape(1, self.SD, self.SD)
    KCR_status = KCR_status * outputs_14[7]

    # === TIMESTEP 15 ===
    outputs_15 = self.model.forward(h_current,
                                    y[15:16, :, :],
                                    jac_fh[15:16, :, :].reshape(1, self.SD, self.SD),
                                    jac_Ch[15:16, :, :].reshape(1, self.MD, self.SD),
                                    P_current,
                                    Kt[15:16, :, :].reshape(1, self.MD, self.SD))
    h_current = outputs_15[0].reshape(1, 1, self.SD)
    delta_y_current = delta_y_current + outputs_15[2]
    CPCT_cov_current = CPCT_cov_current + outputs_15[5]
    P_current = outputs_15[6].reshape(1, self.SD, self.SD)
    KCR_status = KCR_status * outputs_15[7]

    # === TIMESTEP 16 ===
    outputs_16 = self.model.forward(h_current,
                                    y[16:17, :, :],
                                    jac_fh[16:17, :, :].reshape(1, self.SD, self.SD),
                                    jac_Ch[16:17, :, :].reshape(1, self.MD, self.SD),
                                    P_current,
                                    Kt[16:17, :, :].reshape(1, self.MD, self.SD))
    h_current = outputs_16[0].reshape(1, 1, self.SD)
    delta_y_current = delta_y_current + outputs_16[2]
    CPCT_cov_current = CPCT_cov_current + outputs_16[5]
    P_current = outputs_16[6].reshape(1, self.SD, self.SD)
    KCR_status = KCR_status * outputs_16[7]

    # === TIMESTEP 17 ===
    outputs_17 = self.model.forward(h_current,
                                    y[17:18, :, :],
                                    jac_fh[17:18, :, :].reshape(1, self.SD, self.SD),
                                    jac_Ch[17:18, :, :].reshape(1, self.MD, self.SD),
                                    P_current,
                                    Kt[17:18, :, :].reshape(1, self.MD, self.SD))
    h_current = outputs_17[0].reshape(1, 1, self.SD)
    delta_y_current = delta_y_current + outputs_17[2]
    CPCT_cov_current = CPCT_cov_current + outputs_17[5]
    P_current = outputs_17[6].reshape(1, self.SD, self.SD)
    KCR_status = KCR_status * outputs_17[7]

    # === TIMESTEP 18 ===
    outputs_18 = self.model.forward(h_current,
                                    y[18:19, :, :],
                                    jac_fh[18:19, :, :].reshape(1, self.SD, self.SD),
                                    jac_Ch[18:19, :, :].reshape(1, self.MD, self.SD),
                                    P_current,
                                    Kt[18:19, :, :].reshape(1, self.MD, self.SD))
    h_current = outputs_18[0].reshape(1, 1, self.SD)
    delta_y_current = delta_y_current + outputs_18[2]
    CPCT_cov_current = CPCT_cov_current + outputs_18[5]
    P_current = outputs_18[6].reshape(1, self.SD, self.SD)
    KCR_status = KCR_status * outputs_18[7]

    # === TIMESTEP 19 ===
    outputs_19 = self.model.forward(h_current,
                                    y[19:20, :, :],
                                    jac_fh[19:20, :, :].reshape(1, self.SD, self.SD),
                                    jac_Ch[19:20, :, :].reshape(1, self.MD, self.SD),
                                    P_current,
                                    Kt[19:20, :, :].reshape(1, self.MD, self.SD))
    h_current = outputs_19[0].reshape(1, 1, self.SD)
    delta_y_current = delta_y_current + outputs_19[2]
    CPCT_cov_current = CPCT_cov_current + outputs_19[5]
    P_current = outputs_19[6].reshape(1, self.SD, self.SD)
    KCR_status = KCR_status * outputs_19[7]

    # === TIMESTEP 20 ===
    outputs_20 = self.model.forward(h_current,
                                    y[20:21, :, :],
                                    jac_fh[20:21, :, :].reshape(1, self.SD, self.SD),
                                    jac_Ch[20:21, :, :].reshape(1, self.MD, self.SD),
                                    P_current,
                                    Kt[20:21, :, :].reshape(1, self.MD, self.SD))
    h_current = outputs_20[0].reshape(1, 1, self.SD)
    delta_y_current = delta_y_current + outputs_20[2]
    CPCT_cov_current = CPCT_cov_current + outputs_20[5]
    P_current = outputs_20[6].reshape(1, self.SD, self.SD)
    KCR_status = KCR_status * outputs_20[7]

    # === TIMESTEP 21 ===
    outputs_21 = self.model.forward(h_current,
                                    y[21:22, :, :],
                                    jac_fh[21:22, :, :].reshape(1, self.SD, self.SD),
                                    jac_Ch[21:22, :, :].reshape(1, self.MD, self.SD),
                                    P_current,
                                    Kt[21:22, :, :].reshape(1, self.MD, self.SD))
    h_current = outputs_21[0].reshape(1, 1, self.SD)
    delta_y_current = delta_y_current + outputs_21[2]
    CPCT_cov_current = CPCT_cov_current + outputs_21[5]
    P_current = outputs_21[6].reshape(1, self.SD, self.SD)
    KCR_status = KCR_status * outputs_21[7]

    # === TIMESTEP 22 ===
    outputs_22 = self.model.forward(h_current,
                                    y[22:23, :, :],
                                    jac_fh[22:23, :, :].reshape(1, self.SD, self.SD),
                                    jac_Ch[22:23, :, :].reshape(1, self.MD, self.SD),
                                    P_current,
                                    Kt[22:23, :, :].reshape(1, self.MD, self.SD))
    h_current = outputs_22[0].reshape(1, 1, self.SD)
    delta_y_current = delta_y_current + outputs_22[2]
    CPCT_cov_current = CPCT_cov_current + outputs_22[5]
    P_current = outputs_22[6].reshape(1, self.SD, self.SD)
    KCR_status = KCR_status * outputs_22[7]

    # === TIMESTEP 23 ===
    outputs_23 = self.model.forward(h_current,
                                    y[23:24, :, :],
                                    jac_fh[23:24, :, :].reshape(1, self.SD, self.SD),
                                    jac_Ch[23:24, :, :].reshape(1, self.MD, self.SD),
                                    P_current,
                                    Kt[23:24, :, :].reshape(1, self.MD, self.SD))
    h_current = outputs_23[0].reshape(1, 1, self.SD)
    delta_y_current = delta_y_current + outputs_23[2]
    CPCT_cov_current = CPCT_cov_current + outputs_23[5]
    P_current = outputs_23[6].reshape(1, self.SD, self.SD)
    KCR_status = KCR_status * outputs_23[7]

    # === TIMESTEP 24 ===
    outputs_24 = self.model.forward(h_current,
                                    y[24:25, :, :],
                                    jac_fh[24:25, :, :].reshape(1, self.SD, self.SD),
                                    jac_Ch[24:25, :, :].reshape(1, self.MD, self.SD),
                                    P_current,
                                    Kt[24:25, :, :].reshape(1, self.MD, self.SD))
    h_current = outputs_24[0].reshape(1, 1, self.SD)
    delta_y_current = delta_y_current + outputs_24[2]
    CPCT_cov_current = CPCT_cov_current + outputs_24[5]
    P_current = outputs_24[6].reshape(1, self.SD, self.SD)
    KCR_status = KCR_status * outputs_24[7]

    # === TIMESTEP 25 ===
    outputs_25 = self.model.forward(h_current,
                                    y[25:26, :, :],
                                    jac_fh[25:26, :, :].reshape(1, self.SD, self.SD),
                                    jac_Ch[25:26, :, :].reshape(1, self.MD, self.SD),
                                    P_current,
                                    Kt[25:26, :, :].reshape(1, self.MD, self.SD))
    h_current = outputs_25[0].reshape(1, 1, self.SD)
    delta_y_current = delta_y_current + outputs_25[2]
    CPCT_cov_current = CPCT_cov_current + outputs_25[5]
    P_current = outputs_25[6].reshape(1, self.SD, self.SD)
    KCR_status = KCR_status * outputs_25[7]

    # === TIMESTEP 26 ===
    outputs_26 = self.model.forward(h_current,
                                    y[26:27, :, :],
                                    jac_fh[26:27, :, :].reshape(1, self.SD, self.SD),
                                    jac_Ch[26:27, :, :].reshape(1, self.MD, self.SD),
                                    P_current,
                                    Kt[26:27, :, :].reshape(1, self.MD, self.SD))
    h_current = outputs_26[0].reshape(1, 1, self.SD)
    delta_y_current = delta_y_current + outputs_26[2]
    CPCT_cov_current = CPCT_cov_current + outputs_26[5]
    P_current = outputs_26[6].reshape(1, self.SD, self.SD)
    KCR_status = KCR_status * outputs_26[7]

    # === TIMESTEP 27 ===
    outputs_27 = self.model.forward(h_current,
                                    y[27:28, :, :],
                                    jac_fh[27:28, :, :].reshape(1, self.SD, self.SD),
                                    jac_Ch[27:28, :, :].reshape(1, self.MD, self.SD),
                                    P_current,
                                    Kt[27:28, :, :].reshape(1, self.MD, self.SD))
    h_current = outputs_27[0].reshape(1, 1, self.SD)
    delta_y_current = delta_y_current + outputs_27[2]
    CPCT_cov_current = CPCT_cov_current + outputs_27[5]
    P_current = outputs_27[6].reshape(1, self.SD, self.SD)
    KCR_status = KCR_status * outputs_27[7]

    # === TIMESTEP 28 ===
    outputs_28 = self.model.forward(h_current,
                                    y[28:29, :, :],
                                    jac_fh[28:29, :, :].reshape(1, self.SD, self.SD),
                                    jac_Ch[28:29, :, :].reshape(1, self.MD, self.SD),
                                    P_current,
                                    Kt[28:29, :, :].reshape(1, self.MD, self.SD))
    h_current = outputs_28[0].reshape(1, 1, self.SD)
    delta_y_current = delta_y_current + outputs_28[2]
    CPCT_cov_current = CPCT_cov_current + outputs_28[5]
    P_current = outputs_28[6].reshape(1, self.SD, self.SD)
    KCR_status = KCR_status * outputs_28[7]

    # === TIMESTEP 29 ===
    outputs_29 = self.model.forward(h_current,
                                    y[29:30, :, :],
                                    jac_fh[29:30, :, :].reshape(1, self.SD, self.SD),
                                    jac_Ch[29:30, :, :].reshape(1, self.MD, self.SD),
                                    P_current,
                                    Kt[29:30, :, :].reshape(1, self.MD, self.SD))
    h_current = outputs_29[0].reshape(1, 1, self.SD)
    delta_y_current = delta_y_current + outputs_29[2]
    CPCT_cov_current = CPCT_cov_current + outputs_29[5]
    P_current = outputs_29[6].reshape(1, self.SD, self.SD)
    KCR_status = KCR_status * outputs_29[7]

    # === TIMESTEP 30 ===
    outputs_30 = self.model.forward(h_current,
                                    y[30:31, :, :],
                                    jac_fh[30:31, :, :].reshape(1, self.SD, self.SD),
                                    jac_Ch[30:31, :, :].reshape(1, self.MD, self.SD),
                                    P_current,
                                    Kt[30:31, :, :].reshape(1, self.MD, self.SD))
    h_current = outputs_30[0].reshape(1, 1, self.SD)
    delta_y_current = delta_y_current + outputs_30[2]
    CPCT_cov_current = CPCT_cov_current + outputs_30[5]
    P_current = outputs_30[6].reshape(1, self.SD, self.SD)
    KCR_status = KCR_status * outputs_30[7]

    # === TIMESTEP 31 ===
    outputs_31 = self.model.forward(h_current,
                                    y[31:32, :, :],
                                    jac_fh[31:32, :, :].reshape(1, self.SD, self.SD),
                                    jac_Ch[31:32, :, :].reshape(1, self.MD, self.SD),
                                    P_current,
                                    Kt[31:32, :, :].reshape(1, self.MD, self.SD))
    h_current = outputs_31[0].reshape(1, 1, self.SD)
    delta_y_current = delta_y_current + outputs_31[2]
    CPCT_cov_current = CPCT_cov_current + outputs_31[5]
    P_current = outputs_31[6].reshape(1, self.SD, self.SD)
    KCR_status = KCR_status * outputs_31[7]

    return h_current, P_current, delta_y_current, CPCT_cov_current, KCR_status


def forward64(self, h, P, delta_y, CPCT_cov, y, jac_fh, jac_Ch, Kt):
    """
    Forward pass with exactly 64 timesteps (EZKL-compatible)

    Args:
        h: Initial hidden state [1, 1, SD]
        P: Initial covariance matrix [1, SD, SD]
        delta_y: Initial residual [1, 1, is_r]
        CPCT_cov: Initial residual covariance [1, is_r, is_r]
        y: Observations for 64 timesteps [64, obs_dim]
        jac_fh: Jacobian fh for 64 timesteps [64, ...]
        jac_Ch: Jacobian Ch for 64 timesteps [64, ...]
        Kt: Kalman gain for 64 timesteps [64, ...]
    """

    # Initialize states
    h_current = h.clone()
    P_current = P.clone()
    delta_y_current = delta_y.reshape(1, 1, self.model.is_r)
    CPCT_cov_current = CPCT_cov.reshape(1, self.model.is_r, self.model.is_r)

    # === TIMESTEP 0 ===
    outputs_0 = self.model.forward(h_current,
                                   y[0:1, :, :],
                                   jac_fh[0:1, :, :].reshape(1, self.SD, self.SD),
                                   jac_Ch[0:1, :, :].reshape(1, self.MD, self.SD),
                                   P_current,
                                   Kt[0:1, :, :].reshape(1, self.MD, self.SD))
    h_current = outputs_0[0].reshape(1, 1, self.SD)
    delta_y_current = delta_y_current + outputs_0[2]
    CPCT_cov_current = CPCT_cov_current + outputs_0[5]
    P_current = outputs_0[6].reshape(1, self.SD, self.SD)
    KCR_status = outputs_0[7]
    CPCT_cov_current = CPCT_cov_current + outputs_13[5]
    P_current = outputs_13[6].reshape(1, self.SD, self.SD)
    KCR_status = KCR_status * outputs_13[7]

    # === TIMESTEP 14 ===
    outputs_14 = self.model.forward(h_current,
                                    y[14:15, :, :],
                                    jac_fh[14:15, :, :].reshape(1, self.SD, self.SD),
                                    jac_Ch[14:15, :, :].reshape(1, self.MD, self.SD),
                                    P_current,
                                    Kt[14:15, :, :].reshape(1, self.MD, self.SD))
    h_current = outputs_14[0].reshape(1, 1, self.SD)
    delta_y_current = delta_y_current + outputs_14[2]
    CPCT_cov_current = CPCT_cov_current + outputs_14[5]
    P_current = outputs_14[6].reshape(1, self.SD, self.SD)
    KCR_status = KCR_status * outputs_14[7]

    # === TIMESTEP 15 ===
    outputs_15 = self.model.forward(h_current,
                                    y[15:16, :, :],
                                    jac_fh[15:16, :, :].reshape(1, self.SD, self.SD),
                                    jac_Ch[15:16, :, :].reshape(1, self.MD, self.SD),
                                    P_current,
                                    Kt[15:16, :, :].reshape(1, self.MD, self.SD))
    h_current = outputs_15[0].reshape(1, 1, self.SD)
    delta_y_current = delta_y_current + outputs_15[2]
    CPCT_cov_current = CPCT_cov_current + outputs_15[5]
    P_current = outputs_15[6].reshape(1, self.SD, self.SD)
    KCR_status = KCR_status * outputs_15[7]

    return h_current, P_current, delta_y_current, CPCT_cov_current, KCR_status


def forward32(self, h, P, delta_y, CPCT_cov, y, jac_fh, jac_Ch, Kt):
    """
    Forward pass with exactly 32 timesteps (EZKL-compatible)

    Args:
        h: Initial hidden state [1, 1, SD]
        P: Initial covariance matrix [1, SD, SD]
        delta_y: Initial residual [1, 1, is_r]
        CPCT_cov: Initial residual covariance [1, is_r, is_r]
        y: Observations for 32 timesteps [32, obs_dim]
        jac_fh: Jacobian fh for 32 timesteps [32, ...]
        jac_Ch: Jacobian Ch for 32 timesteps [32, ...]
        Kt: Kalman gain for 32 timesteps [32, ...]
    """

    # Initialize states
    h_current = h.clone()
    P_current = P.clone()
    delta_y_current = delta_y.reshape(1, 1, self.model.is_r)
    CPCT_cov_current = CPCT_cov.reshape(1, self.model.is_r, self.model.is_r)

    # === TIMESTEP 0 ===
    outputs_0 = self.model.forward(h_current,
                                   y[0:1, :, :],
                                   jac_fh[0:1, :, :].reshape(1, self.SD, self.SD),
                                   jac_Ch[0:1, :, :].reshape(1, self.MD, self.SD),
                                   P_current,
                                   Kt[0:1, :, :].reshape(1, self.MD, self.SD))
    h_current = outputs_0[0].reshape(1, 1, self.SD)
    delta_y_current = delta_y_current + outputs_0[2]
    CPCT_cov_current = CPCT_cov_current + outputs_0[5]
    P_current = outputs_0[6].reshape(1, self.SD, self.SD)
    KCR_status = outputs_0[7]

    # === TIMESTEP 1 ===
    outputs_1 = self.model.forward(h_current,
                                   y[1:2, :, :],
                                   jac_fh[1:2, :, :].reshape(1, self.SD, self.SD),
                                   jac_Ch[1:2, :, :].reshape(1, self.MD, self.SD),
                                   P_current,
                                   Kt[1:2, :, :].reshape(1, self.MD, self.SD))
    h_current = outputs_1[0].reshape(1, 1, self.SD)
    delta_y_current = delta_y_current + outputs_1[2]
    CPCT_cov_current = CPCT_cov_current + outputs_1[5]
    P_current = outputs_1[6].reshape(1, self.SD, self.SD)
    KCR_status = KCR_status * outputs_1[7]

    # === TIMESTEP 2 ===
    outputs_2 = self.model.forward(h_current,
                                   y[2:3, :, :],
                                   jac_fh[2:3, :, :].reshape(1, self.SD, self.SD),
                                   jac_Ch[2:3, :, :].reshape(1, self.MD, self.SD),
                                   P_current,
                                   Kt[2:3, :, :].reshape(1, self.MD, self.SD))
    h_current = outputs_2[0].reshape(1, 1, self.SD)
    delta_y_current = delta_y_current + outputs_2[2]
    CPCT_cov_current = CPCT_cov_current + outputs_2[5]
    P_current = outputs_2[6].reshape(1, self.SD, self.SD)
    KCR_status = KCR_status * outputs_2[7]

    # === TIMESTEP 3 ===
    outputs_3 = self.model.forward(h_current,
                                   y[3:4, :, :],
                                   jac_fh[3:4, :, :].reshape(1, self.SD, self.SD),
                                   jac_Ch[3:4, :, :].reshape(1, self.MD, self.SD),
                                   P_current,
                                   Kt[3:4, :, :].reshape(1, self.MD, self.SD))
    h_current = outputs_3[0].reshape(1, 1, self.SD)
    delta_y_current = delta_y_current + outputs_3[2]
    CPCT_cov_current = CPCT_cov_current + outputs_3[5]
    P_current = outputs_3[6].reshape(1, self.SD, self.SD)
    KCR_status = KCR_status * outputs_3[7]

    # === TIMESTEP 4 ===
    outputs_4 = self.model.forward(h_current,
                                   y[4:5, :, :],
                                   jac_fh[4:5, :, :].reshape(1, self.SD, self.SD),
                                   jac_Ch[4:5, :, :].reshape(1, self.MD, self.SD),
                                   P_current,
                                   Kt[4:5, :, :].reshape(1, self.MD, self.SD))
    h_current = outputs_4[0].reshape(1, 1, self.SD)
    delta_y_current = delta_y_current + outputs_4[2]
    CPCT_cov_current = CPCT_cov_current + outputs_4[5]
    P_current = outputs_4[6].reshape(1, self.SD, self.SD)
    KCR_status = KCR_status * outputs_4[7]

    # === TIMESTEP 5 ===
    outputs_5 = self.model.forward(h_current,
                                   y[5:6, :, :],
                                   jac_fh[5:6, :, :].reshape(1, self.SD, self.SD),
                                   jac_Ch[5:6, :, :].reshape(1, self.MD, self.SD),
                                   P_current,
                                   Kt[5:6, :, :].reshape(1, self.MD, self.SD))
    h_current = outputs_5[0].reshape(1, 1, self.SD)
    delta_y_current = delta_y_current + outputs_5[2]
    CPCT_cov_current = CPCT_cov_current + outputs_5[5]
    P_current = outputs_5[6].reshape(1, self.SD, self.SD)
    KCR_status = KCR_status * outputs_5[7]

    # === TIMESTEP 6 ===
    outputs_6 = self.model.forward(h_current,
                                   y[6:7, :, :],
                                   jac_fh[6:7, :, :].reshape(1, self.SD, self.SD),
                                   jac_Ch[6:7, :, :].reshape(1, self.MD, self.SD),
                                   P_current,
                                   Kt[6:7, :, :].reshape(1, self.MD, self.SD))
    h_current = outputs_6[0].reshape(1, 1, self.SD)
    delta_y_current = delta_y_current + outputs_6[2]
    CPCT_cov_current = CPCT_cov_current + outputs_6[5]
    P_current = outputs_6[6].reshape(1, self.SD, self.SD)
    KCR_status = KCR_status * outputs_6[7]

    # === TIMESTEP 7 ===
    outputs_7 = self.model.forward(h_current,
                                   y[7:8, :, :],
                                   jac_fh[7:8, :, :].reshape(1, self.SD, self.SD),
                                   jac_Ch[7:8, :, :].reshape(1, self.MD, self.SD),
                                   P_current,
                                   Kt[7:8, :, :].reshape(1, self.MD, self.SD))
    h_current = outputs_7[0].reshape(1, 1, self.SD)
    delta_y_current = delta_y_current + outputs_7[2]
    CPCT_cov_current = CPCT_cov_current + outputs_7[5]
    P_current = outputs_7[6].reshape(1, self.SD, self.SD)
    KCR_status = KCR_status * outputs_7[7]

    # === TIMESTEP 8 ===
    outputs_8 = self.model.forward(h_current,
                                   y[8:9, :, :],
                                   jac_fh[8:9, :, :].reshape(1, self.SD, self.SD),
                                   jac_Ch[8:9, :, :].reshape(1, self.MD, self.SD),
                                   P_current,
                                   Kt[8:9, :, :].reshape(1, self.MD, self.SD))
    h_current = outputs_8[0].reshape(1, 1, self.SD)
    delta_y_current = delta_y_current + outputs_8[2]
    CPCT_cov_current = CPCT_cov_current + outputs_8[5]
    P_current = outputs_8[6].reshape(1, self.SD, self.SD)
    KCR_status = KCR_status * outputs_8[7]

    # === TIMESTEP 9 ===
    outputs_9 = self.model.forward(h_current,
                                   y[9:10, :, :],
                                   jac_fh[9:10, :, :].reshape(1, self.SD, self.SD),
                                   jac_Ch[9:10, :, :].reshape(1, self.MD, self.SD),
                                   P_current,
                                   Kt[9:10, :, :].reshape(1, self.MD, self.SD))
    h_current = outputs_9[0].reshape(1, 1, self.SD)
    delta_y_current = delta_y_current + outputs_9[2]
    CPCT_cov_current = CPCT_cov_current + outputs_9[5]
    P_current = outputs_9[6].reshape(1, self.SD, self.SD)
    KCR_status = KCR_status * outputs_9[7]

    # === TIMESTEP 10 ===
    outputs_10 = self.model.forward(h_current,
                                    y[10:11, :, :],
                                    jac_fh[10:11, :, :].reshape(1, self.SD, self.SD),
                                    jac_Ch[10:11, :, :].reshape(1, self.MD, self.SD),
                                    P_current,
                                    Kt[10:11, :, :].reshape(1, self.MD, self.SD))
    h_current = outputs_10[0].reshape(1, 1, self.SD)
    delta_y_current = delta_y_current + outputs_10[2]
    CPCT_cov_current = CPCT_cov_current + outputs_10[5]
    P_current = outputs_10[6].reshape(1, self.SD, self.SD)
    KCR_status = KCR_status * outputs_10[7]

    # === TIMESTEP 11 ===
    outputs_11 = self.model.forward(h_current,
                                    y[11:12, :, :],
                                    jac_fh[11:12, :, :].reshape(1, self.SD, self.SD),
                                    jac_Ch[11:12, :, :].reshape(1, self.MD, self.SD),
                                    P_current,
                                    Kt[11:12, :, :].reshape(1, self.MD, self.SD))
    h_current = outputs_11[0].reshape(1, 1, self.SD)
    delta_y_current = delta_y_current + outputs_11[2]
    CPCT_cov_current = CPCT_cov_current + outputs_11[5]
    P_current = outputs_11[6].reshape(1, self.SD, self.SD)
    KCR_status = KCR_status * outputs_11[7]

    # === TIMESTEP 12 ===
    outputs_12 = self.model.forward(h_current,
                                    y[12:13, :, :],
                                    jac_fh[12:13, :, :].reshape(1, self.SD, self.SD),
                                    jac_Ch[12:13, :, :].reshape(1, self.MD, self.SD),
                                    P_current,
                                    Kt[12:13, :, :].reshape(1, self.MD, self.SD))
    h_current = outputs_12[0].reshape(1, 1, self.SD)
    delta_y_current = delta_y_current + outputs_12[2]
    CPCT_cov_current = CPCT_cov_current + outputs_12[5]
    P_current = outputs_12[6].reshape(1, self.SD, self.SD)
    KCR_status = KCR_status * outputs_12[7]

    # === TIMESTEP 13 ===
    outputs_13 = self.model.forward(h_current,
                                    y[13:14, :, :],
                                    jac_fh[13:14, :, :].reshape(1, self.SD, self.SD),
                                    jac_Ch[13:14, :, :].reshape(1, self.MD, self.SD),
                                    P_current,
                                    Kt[13:14, :, :].reshape(1, self.MD, self.SD))
    h_current = outputs_13[0].reshape(1, 1, self.SD)
    delta_y_current = delta_y_current + outputs_13[2]