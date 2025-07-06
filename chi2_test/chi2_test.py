import torch, json, ezkl, asyncio,sys,os
from scipy.stats import chi2
import numpy as np
# sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
# from src.HypothesisTest import Chi2CDFLookup

class Chi2CDFLookup(torch.nn.Module):
    def __init__(self,num_points,MD):
        self.num_points = num_points
        self.MD = MD
        super().__init__()

    def forward_sigmoid(self,x,xs,cdf_vals):
        k = self.MD
        x = x.to(dtype=torch.float32)
        k = torch.tensor(k).to(dtype=torch.float32)
        z = ((x / k).pow(1 / 3) - (1 - 2 / (9 * k))) / torch.sqrt(2 / (9 * k))
        return torch.sigmoid(z)  # proxy for standard normal CDF

    def forward(self,x,xs,cdf_vals):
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


async def async_compile( data_path, compiled_model_path, witness_path):
    res = await ezkl.gen_witness(data_path, compiled_model_path, witness_path)
    return res


async def async_srs(settings_path):
    res = await ezkl.get_srs(settings_path)
    return res

ZKP_MODE=0
if "ZKP_MODE" in os.environ.keys():
    ZKP_MODE = int(os.environ["ZKP_MODE"])

df=5
num_points = 100
max=100
pvalue_lookup = Chi2CDFLookup(num_points,df)
xs = np.linspace(0, max, num_points)
cdf_values = chi2.cdf(xs, df)

data = [21.138702392578125,42.27838134765625]

inp = torch.tensor(data[0]).reshape(1,1)
pval_lookedup = pvalue_lookup.forward(inp,torch.tensor(xs),torch.tensor(cdf_values))

actual = chi2.cdf(data[0],df=5)


alpha = 0.005
alarm_status = torch.where(pval_lookedup < alpha ,torch.tensor([1.0]),torch.tensor([0.0]))
print(pval_lookedup,actual,alarm_status)

if ZKP_MODE:
    xs_tensor = torch.tensor(xs)
    cdf_tensor = torch.tensor(cdf_values)
    torch.onnx.export(pvalue_lookup, (inp,xs_tensor,cdf_tensor), "./chi2_test.onnx",
                          input_names=["inp","xs","cdf_values"], output_names=["cdf"], opset_version=17,
                          do_constant_folding=True, export_params=True)

    py_run_args_chi2_test = ezkl.PyRunArgs()
    py_run_args_chi2_test.input_visibility = "hashed"
    py_run_args_chi2_test.output_visibility = "public"
    py_run_args_chi2_test.param_visibility = "private"  # private by default
    py_run_args_chi2_test.logrows = 20
    py_run_args_chi2_test.input_scale = 10
    py_run_args_chi2_test.param_scale = 10

    res1 = ezkl.gen_settings("./chi2_test.onnx", "./settings_chi2_test.json", py_run_args=py_run_args_chi2_test)


    res2 = ezkl.compile_circuit("./chi2_test.onnx", "./chi2_test.compiled", "./settings_chi2_test.json")

    res3 = ezkl.setup("./chi2_test.compiled", "./chi2_test.vk", "./chi2_test.pk", )

    # ezkl.get_srs("./settings_chi2_test.json")

    inp = inp.tolist()
    xs = xs_tensor.tolist()
    cdf_values = cdf_tensor.tolist()


    for i in range(2):
        #0.5*i = 0.578125
        hypothesis_input_data = dict(input_data=[[data[i]], xs, cdf_values])
        json.dump(hypothesis_input_data, open(f"./input_chi2_test_{i}.json", 'w'))

        # ezkl.gen_witness("./input_chi2_test.json", "./chi2_test.compiled", "./witness_chi2_test.json")

        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop = asyncio.new_event_loop()
        res = loop.run_until_complete(async_srs(f"./settings_chi2_test.json"))
        res = loop.run_until_complete(async_compile(f"./input_chi2_test_{i}.json", f"./chi2_test.compiled", f"./witness_chi2_test_{i}.json"))
        loop.close()

        res = ezkl.prove(f"./witness_chi2_test_{i}.json", f"./chi2_test.compiled", f"./chi2_test.pk", f"./chi2_test_{i}.pf", "single", )
