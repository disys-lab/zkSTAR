import torch
import os
from src.KFLSTMModel import JacobianWrapperF
from src.KFLSTMModel import JacobianWrapperC
from src.KFLSTMModel import KFLSTMModel, JacobianF, JacobianC

class PredictionWrapper(torch.nn.Module):
    def __init__(self, model,  SD, MD, ht_test,D):
        super(PredictionWrapper, self).__init__()
        self.model = model
        self.period_start = 0
        self.SD = SD
        self.MD = MD
        self.ht_test = ht_test
        self.jac_fh = []
        self.jac_Ch = []
        self.D = D
        # if "D_VAL" in os.environ.keys():
        #     self.D = int(os.environ["D_VAL"])

    def forward_yield_jacobians(self,h,):

        self.jac_Ch = []
        self.jac_fh = []
        self.P = []
        self.Kt = []

        forecast_horizon = self.D
        for i in range(forecast_horizon):
            start = i + self.period_start
            end = start + 1

            y = self.ht_test[start:end, :, self.SD:self.SD + self.MD].reshape(1, 1, self.MD)

            h,jac_fh,jac_Ch,P,Kt = self.model.forward_yield_jacobians(h, y)
            self.jac_fh.append(jac_fh)
            self.jac_Ch.append(jac_Ch)
            self.P.append(P)
            # print(start,end,torch.linalg.norm(Kt),torch.linalg.norm(jac_Ch),)
            self.Kt.append(Kt)

    # Data Dump Order -> [h_array, P_array, dy_array, CPCT_cov_array, y_array, jac_fh_array, jac_Ch_array, Kt_array]
    # h,P,dy,CPCT_cov,y,jac_fh,jac_Ch,Kt
        # h,P,dy,CPCT_cov,y,jac_fh,jac_Ch,Kt
    def forward(self, h, P, delta_y, CPCT_cov, y, jac_fh, jac_Ch, Kt):
        """
        Forward pass with exactly 8 timesteps (EZKL-compatible)

        Args:
            h: Initial hidden state [1, 1, SD]
            P: Initial covariance matrix [1, SD, SD]
            delta_y: Initial residual [1, 1, is_r]
            CPCT_cov: Initial residual covariance [1, is_r, is_r]
            y: Observations for 8 timesteps [8, obs_dim]
            jac_fh: Jacobian fh for 8 timesteps [8, ...]
            jac_Ch: Jacobian Ch for 8 timesteps [8, ...]
            Kt: Kalman gain for 8 timesteps [8, ...]
        """

        # Initialize states
        h_current = h.clone()
        P_current = P.clone()
        delta_y_current = delta_y.reshape(1, 1, self.model.is_r)
        CPCT_cov_current = CPCT_cov.reshape(1, self.model.is_r, self.model.is_r)

        # === TIMESTEP 0 ===
        outputs_0 = self.model.forward(
            h_current,
            y[0:1],
            jac_fh[0:1],
            jac_Ch[0:1],
            P_current,
            Kt[0:1]
        )
        h_current = outputs_0[0].reshape(1, 1, self.SD)
        delta_y_current = delta_y_current + outputs_0[2]
        CPCT_cov_current = CPCT_cov_current + outputs_0[5]
        P_current = outputs_0[6].reshape(1, self.SD, self.SD)
        KCR_status = outputs_0[7]

        # === TIMESTEP 1 ===
        outputs_1 = self.model.forward(
            h_current,
            y[1:2],
            jac_fh[1:2],
            jac_Ch[1:2],
            P_current,
            Kt[1:2]
        )
        h_current = outputs_1[0].reshape(1, 1, self.SD)
        delta_y_current = delta_y_current + outputs_1[2]
        CPCT_cov_current = CPCT_cov_current + outputs_1[5]
        P_current = outputs_1[6].reshape(1, self.SD, self.SD)
        KCR_status = KCR_status*outputs_1[7]

        # === TIMESTEP 2 ===
        outputs_2 = self.model.forward(
            h_current,
            y[2:3],
            jac_fh[2:3],
            jac_Ch[2:3],
            P_current,
            Kt[2:3]
        )
        h_current = outputs_2[0].reshape(1, 1, self.SD)
        delta_y_current = delta_y_current + outputs_2[2]
        CPCT_cov_current = CPCT_cov_current + outputs_2[5]
        P_current = outputs_2[6].reshape(1, self.SD, self.SD)
        KCR_status = KCR_status*outputs_2[7]

        # === TIMESTEP 3 ===
        outputs_3 = self.model.forward(
            h_current,
            y[3:4],
            jac_fh[3:4],
            jac_Ch[3:4],
            P_current,
            Kt[3:4]
        )
        h_current = outputs_3[0].reshape(1, 1, self.SD)
        delta_y_current = delta_y_current + outputs_3[2]
        CPCT_cov_current = CPCT_cov_current + outputs_3[5]
        P_current = outputs_3[6].reshape(1, self.SD, self.SD)
        KCR_status = KCR_status*outputs_3[7]

        # === TIMESTEP 4 ===
        outputs_4 = self.model.forward(
            h_current,
            y[4:5],
            jac_fh[4:5],
            jac_Ch[4:5],
            P_current,
            Kt[4:5]
        )
        h_current = outputs_4[0].reshape(1, 1, self.SD)
        delta_y_current = delta_y_current + outputs_4[2]
        CPCT_cov_current = CPCT_cov_current + outputs_4[5]
        P_current = outputs_4[6].reshape(1, self.SD, self.SD)
        KCR_status = KCR_status*outputs_4[7]

        # === TIMESTEP 5 ===
        outputs_5 = self.model.forward(
            h_current,
            y[5:6],
            jac_fh[5:6],
            jac_Ch[5:6],
            P_current,
            Kt[5:6]
        )
        h_current = outputs_5[0].reshape(1, 1, self.SD)
        delta_y_current = delta_y_current + outputs_5[2]
        CPCT_cov_current = CPCT_cov_current + outputs_5[5]
        P_current = outputs_5[6].reshape(1, self.SD, self.SD)
        KCR_status = KCR_status*outputs_5[7]

        # === TIMESTEP 6 ===
        outputs_6 = self.model.forward(
            h_current,
            y[6:7],
            jac_fh[6:7],
            jac_Ch[6:7],
            P_current,
            Kt[6:7]
        )
        h_current = outputs_6[0].reshape(1, 1, self.SD)
        delta_y_current = delta_y_current + outputs_6[2]
        CPCT_cov_current = CPCT_cov_current + outputs_6[5]
        P_current = outputs_6[6].reshape(1, self.SD, self.SD)
        KCR_status = KCR_status*outputs_6[7]

        # === TIMESTEP 7 ===
        outputs_7 = self.model.forward(
            h_current,
            y[7:8],
            jac_fh[7:8],
            jac_Ch[7:8],
            P_current,
            Kt[7:8]
        )
        h_current = outputs_7[0].reshape(1, 1, self.SD)
        delta_y_current = delta_y_current + outputs_7[2]
        CPCT_cov_current = CPCT_cov_current + outputs_7[5]
        P_current = outputs_7[6].reshape(1, self.SD, self.SD)
        KCR_status = KCR_status*outputs_7[7]

        return h_current, P_current, delta_y_current, CPCT_cov_current, KCR_status