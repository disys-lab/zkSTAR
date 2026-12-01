import torch, os


class SVDReconstructionCheck(torch.nn.Module):
    """
    Verifies that an SVD decomposition of the residual covariance is valid.

    Given U and S (where S holds the inverse square-root singular values),
    checks whether U @ S @ S @ U^T ≈ I. This confirms that the SVD factors
    passed into the hypothesis circuit correctly represent the inverse of
    sum_CPCT_cov, which is required for the chi-squared whitening step.

    Args:
        MD (int): Dimension of the measurement space (number of sensors).
        rtol (float): Relative tolerance for the allclose check. Default 1e-12.
        atol (float): Absolute tolerance for the allclose check. Default 0.1.
    """
    def __init__(self,MD,rtol=1e-12, atol=0.1):
        super().__init__()
        self.rtol = rtol

        self.atol = float(os.environ.get("MAX_SVD_TOL",atol))
        #self.atol = atol
        self.MD = MD
        self.Ir = torch.eye(self.MD,self.MD)

    def forward(self, sum_CPCT_cov, U, S):
        """
        Args:
            sum_CPCT_cov (torch.Tensor): DVAL-aggregated residual covariance (MD x MD).
            U (torch.Tensor): Left singular vectors from SVD of sum_CPCT_cov (MD x MD).
            S (torch.Tensor): Diagonal matrix of inverse square-root singular values (MD x MD).

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                - is_allclose (torch.Tensor): Scalar in {0, 1}; 1 if reconstruction passes.
                - diff (torch.Tensor): Element-wise absolute difference |I - U S S U^T|.
                - threshold (torch.Tensor): Per-element tolerance used for the check.
        """
        sum_CPCT_cov = sum_CPCT_cov.view(self.MD, self.MD)
        U = U.view(self.MD, self.MD)
        S = S.view(self.MD, self.MD)
        U_T = torch.transpose(U,0,1)
        sum_CPCT_cov_inv = U @ S @ S @ U_T
        rhs = sum_CPCT_cov_inv @ sum_CPCT_cov


        diff_orth = torch.abs(self.Ir - U_T @ U)
        diff_diag = torch.abs(S * (1.0 - self.Ir))
        diff = torch.abs(self.Ir - rhs)
        threshold = self.atol + self.rtol * torch.abs(rhs)
        comp =  (diff < threshold) & (diff_orth < threshold) & (diff_diag < threshold)


        is_allclose_tensor = comp.flatten().float().min()

        return is_allclose_tensor.unsqueeze(0), diff, threshold


class KalmanReconstructionCheck(torch.nn.Module):
    """
    Verifies the optimality of the Kalman gain supplied to the prediction circuit.

    Checks whether CPCT_cov^T @ K^T ≈ C @ P^T, which is the condition implied
    by the optimal Kalman gain K = P C^T (C P C^T + R)^{-1}. This prevents
    a utility from supplying an incorrect gain that would distort the residual.

    Args:
        rtol (float): Relative tolerance. Default 1e-12.
        atol (float): Absolute tolerance. Default 0.1.
    """
    def __init__(self,rtol=1e-12, atol=0.1):
        super().__init__()
        self.rtol = rtol
        self.atol = float(os.environ.get("MAX_KCR_TOL",atol))

    def forward(self, CPCT_cov, jac_Ch, P, KT):
        """
        Args:
            CPCT_cov (torch.Tensor): Innovation covariance C P C^T + R (batch x MD x MD).
            jac_Ch (torch.Tensor): Jacobian of the observation function C w.r.t. h (batch x MD x SD).
            P (torch.Tensor): State error covariance (batch x SD x SD).
            KT (torch.Tensor): Transposed Kalman gain K^T (batch x MD x SD).

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                - is_allclose (torch.Tensor): Scalar in {0, 1}; 1 if the gain check passes.
                - diff (torch.Tensor): Element-wise absolute difference |CPCT_cov^T K^T - C P^T|.
                - threshold (torch.Tensor): Per-element tolerance used for the check.
        """
        PT = P.transpose(1,2)
        CPT = torch.bmm(jac_Ch, PT)
        CPCT_cov_T = CPCT_cov.transpose(1, 2)
        CPCT_covT_KT = CPCT_cov_T @ KT
        diff = torch.abs(CPCT_covT_KT - CPT)

        threshold = self.atol + self.rtol * torch.abs(CPT)
        comp = diff < threshold

        is_allclose_tensor = comp.flatten().float().min()

        return is_allclose_tensor.unsqueeze(0),diff, threshold