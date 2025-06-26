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
        Forward pass with exactly 4 timesteps (EZKL-compatible)

        Args:
            h: Initial hidden state [1, 1, SD]
            P: Initial covariance matrix [1, SD, SD]
            delta_y: Initial residual [1, 1, is_r]
            CPCT_cov: Initial residual covariance [1, is_r, is_r]
            y: Observations for 4 timesteps [4, obs_dim]
            jac_fh: Jacobian fh for 4 timesteps [4, ...]
            jac_Ch: Jacobian Ch for 4 timesteps [4, ...]
            Kt: Kalman gain for 4 timesteps [4, ...]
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

        return h_current, P_current, delta_y_current, CPCT_cov_current, KCR_status