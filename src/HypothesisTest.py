import torch
from scipy.stats import norm,chi2,ncx2
from src.KFLSTMModel import KalmanReconstructionCheck

class Chi2CDFLookupNonZKP(torch.nn.Module):
    def __init__(self,MD):
        self.MD = MD
        super().__init__()

    def forward(self, x, xs, cdf_vals):
        return torch.tensor(chi2.cdf(x.detach().numpy(),df=self.MD))

class Chi2CDFLookup(torch.nn.Module):
    def __init__(self,num_points,MD):
        self.num_points = num_points
        self.MD = MD
        super().__init__()

    def forward_old(self,x,xs,cdf_vals):
        cdf_vals = cdf_vals.reshape(self.num_points)
        xs = xs.reshape(self.num_points)
        x = x.reshape(1)

        ratio = (x - xs[0]) / (xs[self.num_points - 1] - xs[0])
        idx = ratio * (self.num_points - 1)
        idx0 = torch.floor(idx).clamp(0, self.num_points - 2).long()
        idx1 = idx0 +1
        t = (idx - idx0.float())

        idx0_scalar = idx0.item()
        idx1_scalar = idx1.item()

        y0 = cdf_vals[idx0_scalar]
        y1 = cdf_vals[idx1_scalar]

        cdf = (1 - t) * y0 + t * y1
        return cdf

    def forward(self, x, xs, cdf_vals):
        cdf_vals = cdf_vals.reshape(-1)
        xs = xs.reshape(-1)
        x = x.reshape(-1)

        # Ensure xs and cdf_vals have the same length
        assert len(xs) == len(cdf_vals), f"xs length ({len(xs)}) must match cdf_vals length ({len(cdf_vals)})"

        # Calculate the ratio of where x falls in the xs range
        ratio = (x[0] - xs[0]) / (xs[-1] - xs[0])

        # Calculate the continuous index
        idx = ratio * (len(cdf_vals) - 1)

        # Get integer indices for interpolation
        idx0_raw = torch.floor(idx).long()

        # Implement bounds checking without clamp
        # If idx0_raw < 0, use 0; if idx0_raw > max_idx, use max_idx
        max_idx = len(cdf_vals) - 2

        # Create condition masks
        too_small = (idx0_raw < 0).float()
        too_large = (idx0_raw > max_idx).float()
        in_range = 1.0 - too_small - too_large

        # Apply conditions
        idx0 = (too_small * 0 +
                too_large * max_idx +
                in_range * idx0_raw).long()

        idx1 = idx0 + 1

        # Calculate interpolation weight
        t = idx - idx0.float()

        # Use index_select for ONNX compatibility
        y0 = torch.index_select(cdf_vals, 0, idx0.reshape(-1)).squeeze()
        y1 = torch.index_select(cdf_vals, 0, idx1.reshape(-1)).squeeze()

        # Linear interpolation
        cdf = (1 - t) * y0 + t * y1

        return cdf

class SVDReconstructionCheck(torch.nn.Module):
    def __init__(self,MD,rtol=1e-12, atol=1e-2):
        super().__init__()
        self.rtol = rtol
        self.atol = atol
        self.MD = MD
        self.Ir = torch.eye(self.MD,self.MD)

    def forward(self, sum_CPCT_cov, U, S):
        sum_CPCT_cov = sum_CPCT_cov.view(self.MD, self.MD)
        U = U.view(self.MD, self.MD)
        S = S.view(self.MD, self.MD)
        U_T = torch.transpose(U,0,1)
        sum_CPCT_cov_inv = U @ S @ S @ U_T
        rhs = sum_CPCT_cov_inv @ sum_CPCT_cov

        # Simulate allclose: check if max(abs(A - B)) < atol + rtol * abs(B)
        diff = torch.abs(self.Ir - rhs)
        threshold = self.atol + self.rtol * torch.abs(rhs)
        comp = diff < threshold

        is_allclose_tensor = comp.flatten().float().min()

        return is_allclose_tensor.unsqueeze(0)

class HypothesisTest(torch.nn.Module):
    def __init__(self,D,SD,MD,max_lut_val,lu_num_points,alpha=0.005,mode="ZKP"):

        super(HypothesisTest, self).__init__()
        self.forecast_horizon = D
        self.SD = SD
        self.MD = MD
        self.alpha = alpha
        self.alpha_tensor = torch.tensor(alpha)
        UCL = chi2.ppf(1-alpha,df=self.MD)
        self.UCL_tensor = torch.tensor(UCL)
        self.max_lut_val = max_lut_val
        self.lu_num_points= lu_num_points
        # if mode == "ZKP":
        #     self.pvalue_lookup = Chi2CDFLookup(self.lu_num_points,self.MD)
        # else:
        #     self.pvalue_lookup = Chi2CDFLookupNonZKP(self.MD)
        self.pvalue_lookup = Chi2CDFLookup(self.lu_num_points, self.MD)
        self.SVD_check = SVDReconstructionCheck(self.MD)
        self.kalman_recon_check = KalmanReconstructionCheck()

    #def forward(self, sum_dy, sum_CPCT_cov, U, S, xs, cdf_vals, kcr_status_check):
    def forward(self, sum_dy, sum_CPCT_cov, U, S, kcr_status_check):

        sum_dy = sum_dy.reshape(self.MD,1)
        sum_CPCT_cov = sum_CPCT_cov.reshape(self.MD, self.MD)
        svd_check_status = self.SVD_check.forward(sum_CPCT_cov,U,S)
        #kalman_check_status = self.kalman_recon_check.forward(sum_CPCT_cov, jac_Ch, P, Kt)

        red_dy = U @ S @ sum_dy

        red_dy_T = torch.transpose(red_dy,0,1)

        chi_squared_statistic = red_dy_T @ red_dy

        # p_value = 1-self.pvalue_lookup.forward(chi_squared_statistic,xs,cdf_vals)
        #
        # alarm_status = torch.where(p_value < self.alpha_tensor,torch.tensor([1.0]),torch.tensor([0.0]))

        alarm_status = torch.where(chi_squared_statistic > self.UCL_tensor, torch.tensor([1.0]), torch.tensor([0.0]))

        #chi_squared_statistic and p_values are being returned only for reporting purposes
        #in reality, chi_squared_statistic and pvalues are sensitive values that must not be part of public proof output.
        #return self.alpha_tensor, alarm_status, svd_check_status, kcr_status_check, chi_squared_statistic, p_value
        return alarm_status, svd_check_status, kcr_status_check, chi_squared_statistic