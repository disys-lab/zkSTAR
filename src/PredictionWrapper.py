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
    def forward(self,h,P,delta_y,CPCT_cov,y,jac_fh,jac_Ch,Kt):
        h_current = h.clone()

        delta_y_tensor = delta_y.reshape(1,1,self.model.is_r)                   #torch.zeros(1, 1, self.model.is_r, device=h.device)
        CPCT_cov_tensor = CPCT_cov.reshape(1, self.model.is_r,self.model.is_r)  # torch.zeros(1, 1, self.model.is_r, self.model.is_r, device=h.device)

        outputs = self.model.forward(h_current, y, jac_fh,jac_Ch,P,Kt)

        h_current = outputs[0].reshape(1,1,self.SD)  # Update hidden state
        delta_y_tensor = delta_y_tensor + outputs[2]
        CPCT_cov_tensor = CPCT_cov_tensor + outputs[5]
        P = outputs[6].reshape(1,self.SD,self.SD)
        KCR_status_check = outputs[7]

        return h_current, P, delta_y_tensor, CPCT_cov_tensor, KCR_status_check

        # cov_h_tensor = torch.zeros(1, self.D, self.model.is_f, self.model.is_f, device=h.device)
        # cov_r_tensor = torch.zeros(1, self.D, self.model.is_r, self.model.is_r, device=h.device)
        # KCR_status_check = torch.tensor([1.0])

        # start = i + self.period_start
        # end = start + 1
        #
        # y = self.ht_test[start:end, :, self.SD:self.SD + self.MD].reshape(1, 1, self.MD)
        # cov_h_tensor = cov_h_tensor + outputs[3]
        # cov_r_tensor = cov_r_tensor + outputs[4]

    def forward_Dloop(self,h,P,delta_y,CPCT_cov,):
        h_current = h.clone()

        delta_y_tensor = delta_y.reshape(1,1,self.model.is_r)                   #torch.zeros(1, 1, self.model.is_r, device=h.device)
        CPCT_cov_tensor = CPCT_cov.reshape(1, self.model.is_r,self.model.is_r)  # torch.zeros(1, 1, self.model.is_r, self.model.is_r, device=h.device)
        cov_h_tensor = torch.zeros(1, self.D, self.model.is_f, self.model.is_f, device=h.device)
        cov_r_tensor = torch.zeros(1, self.D, self.model.is_r, self.model.is_r, device=h.device)
        KCR_status_check = torch.tensor([1.0])

        for i in range(self.D):
            start = i + self.period_start
            end = start + 1

            y = self.ht_test[start:end, :, self.SD:self.SD + self.MD].reshape(1, 1, self.MD)

            outputs = self.model.forward(h_current, y, self.jac_fh[i], self.jac_Ch[i], P, self.Kt[i])
            # outputs = self.model.forward(h, y, self.jac_fh[i], self.jac_Ch[i], self.P[i], self.Kt[i])


            h_current = outputs[0].reshape(1,1,self.SD)  # Update hidden state
            delta_y_tensor = delta_y_tensor + outputs[2]
            cov_h_tensor = cov_h_tensor + outputs[3]
            cov_r_tensor = cov_r_tensor + outputs[4]
            CPCT_cov_tensor = CPCT_cov_tensor + outputs[5]
            P = outputs[6].reshape(1,self.SD,self.SD)
            KCR_status_check = KCR_status_check * outputs[7]


        return h_current, P, delta_y_tensor, CPCT_cov_tensor, KCR_status_check #, CPCT_cov_corr_tensor