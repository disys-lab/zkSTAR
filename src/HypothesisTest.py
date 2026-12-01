import torch
from scipy.stats import norm,chi2,ncx2
from src.ComputeChecks import SVDReconstructionCheck, KalmanReconstructionCheck

class Chi2CDFLookupNonZKP(torch.nn.Module):
    """
    Chi-squared CDF lookup using scipy directly. Not ONNX-compatible.
    Used only during non-ZKP testing and training to compute exact p-values.

    Args:
        MD (int): Degrees of freedom for the chi-squared distribution.
    """
    def __init__(self,MD):
        self.MD = MD
        super().__init__()

    def forward(self, x, xs, cdf_vals):
        """Evaluates chi2.cdf(x, df=MD) via scipy. xs and cdf_vals are unused."""
        return torch.tensor(chi2.cdf(x.detach().numpy(),df=self.MD))

class Chi2CDFLookup(torch.nn.Module):
    """
    ONNX-compatible chi-squared CDF approximation via linear interpolation
    over a precomputed lookup table. Used inside the hypothesis test zkSNARK circuit.

    Args:
        num_points (int): Number of points in the lookup table.
        MD (int): Degrees of freedom for the chi-squared distribution.
    """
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
        """
        Approximates chi2.cdf(x, df=MD) by linearly interpolating in the lookup table.

        Args:
            x (torch.Tensor): The test statistic value to look up (scalar).
            xs (torch.Tensor): Lookup table x-axis (num_points,).
            cdf_vals (torch.Tensor): Precomputed CDF values at xs (num_points,).

        Returns:
            torch.Tensor: Interpolated CDF value at x (scalar).
        """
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

class HypothesisTest(torch.nn.Module):
    """
    Chi-squared hypothesis test module for the zkSNARK compliance circuit.

    Implements the statistical alarm decision over the DVAL-aggregated EKF residuals.
    Given the summed residual sum_dy and innovation covariance sum_CPCT_cov, computes
    the whitened chi-squared statistic and compares it against the upper control limit
    UCL = chi2.ppf(1 - alpha, df=MD). In ZKP mode, inputs carry one extra column of
    padding to maintain fixed ONNX tensor shapes across different DVAL configurations.

    Args:
        D (int): DVAL interval length (number of EKF steps per proof interval).
        SD (int): State space dimension.
        MD (int): Measurement space dimension (degrees of freedom).
        max_lut_val (float): Maximum value for the chi-squared CDF lookup table.
        lu_num_points (int): Number of points in the CDF lookup table.
        alpha (float): Significance level for the hypothesis test. Default 0.005.
        mode (str): 'ZKP' for circuit-compatible mode, otherwise uses direct scipy CDF.
    """
    def __init__(self,D,SD,MD,max_lut_val,lu_num_points,alpha=0.005,mode="ZKP"):

        super(HypothesisTest, self).__init__()
        self.forecast_horizon = D
        self.SD = SD
        self.MD = MD
        self.alpha = alpha
        self.mode=mode
        self.alpha_tensor = torch.tensor(alpha)
        UCL = chi2.ppf(1-alpha,df=self.MD)
        self.UCL_tensor = torch.tensor(UCL)
        self.SVD_check = SVDReconstructionCheck(self.MD)
        self.kalman_recon_check = KalmanReconstructionCheck()

    def forward(self, sum_dy, sum_CPCT_cov, U, S, kcr_status_check):
        """
        Args:
            sum_dy (torch.Tensor): DVAL-summed residual vector. Shape (MD+1, 1) in ZKP mode.
            sum_CPCT_cov (torch.Tensor): DVAL-summed innovation covariance. Shape (MD, MD+1) in ZKP mode.
            U (torch.Tensor): Left singular vectors of sum_CPCT_cov for whitening. Shape (MD, MD+1) in ZKP mode.
            S (torch.Tensor): Inverse square-root singular value matrix. Shape (MD, MD+1) in ZKP mode.
            kcr_status_check (torch.Tensor): Accumulated Kalman check status across the DVAL interval.

        Returns:
            Tuple of six tensors:
                - alarm_status: 1.0 if chi-squared statistic > UCL, else 0.0.
                - svd_check_status: 1.0 if SVD reconstruction check passes.
                - kcr_status: KCR check result (first element of kcr_status_check).
                - chi_squared_statistic: The computed test statistic (reported only; sensitive in production).
                - svd_diff: Element-wise SVD reconstruction error.
                - svd_threshold: Per-element tolerance used in the SVD check.
        """
        if self.mode == "ZKP":
            kcr_status_check = kcr_status_check.reshape(1,2)
            sum_dy = sum_dy.reshape(self.MD+1,1)
            sum_CPCT_cov = sum_CPCT_cov.reshape(self.MD, self.MD+1)

            sum_dy = sum_dy[:self.MD,:]
            sum_CPCT_cov = sum_CPCT_cov[:self.MD,:self.MD]

            U = U[:self.MD,:self.MD]
            S = S[:self.MD,:self.MD]
        else:
            kcr_status_check = kcr_status_check.reshape(1, 1)
            sum_dy = sum_dy.reshape(self.MD, 1)
            sum_CPCT_cov = sum_CPCT_cov.reshape(self.MD, self.MD)

            sum_dy = sum_dy[:self.MD, :]
            sum_CPCT_cov = sum_CPCT_cov[:self.MD, :self.MD]

            U = U[:self.MD, :self.MD]
            S = S[:self.MD, :self.MD]

        svd_check_status,svd_diff,svd_threshold = self.SVD_check.forward(sum_CPCT_cov,U,S)

        U_T = torch.transpose(U,0,1)

        red_dy = U @ S @ U_T @ sum_dy

        red_dy_T = torch.transpose(red_dy,0,1)

        chi_squared_statistic = red_dy_T @ red_dy

        alarm_status = torch.where(chi_squared_statistic > self.UCL_tensor, torch.tensor([1.0]), torch.tensor([0.0]))

        #chi_squared_statistic are being returned only for reporting purposes
        #in reality, chi_squared_statistic are sensitive values that must not be part of public proof output.
        return alarm_status, svd_check_status, kcr_status_check[:,:1], chi_squared_statistic, svd_diff, svd_threshold