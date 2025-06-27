import torch


class SVDReconstructionCheck(torch.nn.Module):
    def __init__(self,MD,rtol=1e-12, atol=0.1):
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


class KalmanReconstructionCheck(torch.nn.Module):
    def __init__(self,rtol=1e-12, atol=0.1):
        super().__init__()
        self.rtol = rtol
        self.atol = atol

    def forward(self, CPCT_cov, jac_Ch, P, KT):
        # CPT = torch.bmm(jac_Ch, torch.transpose(P, 1, 2))
        # self.CPT = Variable(CPT.clone(), requires_grad=True)
        # Kt = torch.linalg.solve(torch.transpose(CPCT_cov, 1, 2), CPT).detach()
        PT = P.transpose(1,2)
        CPT = torch.bmm(jac_Ch, PT)
        CPCT_cov_T = CPCT_cov.transpose(1, 2)
        CPCT_covT_KT = CPCT_cov_T @ KT
        diff = torch.abs(CPCT_covT_KT - CPT)

        threshold = self.atol + self.rtol * torch.abs(CPT)
        comp = diff < threshold

        is_allclose_tensor = comp.flatten().float().min()

        return is_allclose_tensor.unsqueeze(0)