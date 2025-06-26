import torch
import torch.onnx
from torch.onnx import register_custom_op_symbolic
from torch.autograd.functional import jacobian

# --- Base model ---
class BaseModel(torch.nn.Module):
    def forward(self, x):
        return x ** 2 + torch.sin(x)

# --- Jacobian wrapper ---
class JacobianFn(torch.autograd.Function):
    _stored_jacobians = {}
    _func = None
    _key = None

    @staticmethod
    def forward(ctx, x):
        if torch.onnx.is_in_onnx_export():
            jac = JacobianFn._stored_jacobians.get(JacobianFn._key)
            if jac is None:
                raise RuntimeError("Jacobian not cached for export")
            return jac.detach()
        else:
            jac = torch.autograd.functional.jacobian(JacobianFn._func, x)
            JacobianFn._stored_jacobians[JacobianFn._key] = jac.detach()
            return jac

    @staticmethod
    def symbolic(g, x):
        jac = JacobianFn._stored_jacobians[JacobianFn._key].detach().cpu().float()
        return g.op("Constant", value_t=jac)

# Register symbolic
register_custom_op_symbolic("::JacobianFn", JacobianFn.symbolic, 13)

# --- Top-level model with loop ---
class TopLevelModel(torch.nn.Module):
    def __init__(self, base_model, seq_len=3):
        super().__init__()
        self.base = base_model
        self.seq_len = seq_len

    def my_function(self,x):
        return x.exp().sum()

    def forward_yield_jacobians(self,x):
        outputs = []
        jac_list = []
        for _ in range(self.seq_len):
            jac = jacobian(self.my_function, x).detach()  # JacobianFn.apply(x)
            fx = self.base(x)
            jac_list.append(jac)
            outputs.append(fx + jac.sum())  # Use the Jacobian somehow
            x = fx  # update for next step
        return torch.stack(outputs), torch.stack(jac_list)

    def forward(self, x,jac_list):
        outputs = []
        for i in range(self.seq_len):
            jac = jac_list[i] #jacobian(self.my_function,x).detach() #JacobianFn.apply(x)
            fx = self.base(x)
            outputs.append(fx + jac.sum())  # Use the Jacobian somehow
            x = fx  # update for next step
        return torch.stack(outputs)

# --- Setup and Export ---
base = BaseModel()
x = torch.randn(4, requires_grad=True)

# # # Precompute Jacobian
# JacobianFn._func = base
# JacobianFn._key = "my_key"
# _ = JacobianFn.apply(x)  # Populate the cache

# Before torch.onnx.export, run a dummy forward pass:
# with torch.no_grad():
#     JacobianFn._func = base           # set your function
#     JacobianFn._key = "my_key"        # set the same key you'll use in export
#     dummy_input = torch.randn(4, requires_grad=True)
#     _ = JacobianFn.apply(dummy_input) # actually populates the cache


# Export top-level model
model = TopLevelModel(base)

outputs,jac_list = model.forward_yield_jacobians(x)
print(jac_list)

torch.onnx.export(
    model,
    (x,jac_list),
    "loop_with_jacobian.onnx",
    input_names=["x"],
    output_names=["out"],
    dynamic_axes={"x": {0: "dim"}, "out": {0: "dim"}},
    opset_version=13,
)
