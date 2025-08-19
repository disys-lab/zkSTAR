import torch, json, ezkl, asyncio,os
from torch import nn
import random

"""
The LambdaLookupMask class helps do the following:

1. Stores keys and values. 
2. Keys are sets of parameters.
   For instance, keys can be a tuple belonging to one of these formats:
    (k,) = degree of freedom for chi2 and t- distributions
    (k1,k2) = numerator and denominator degree of freedom for F distribution
    (sample_mu,sample_sigma2) = sample mean and variance values for normal distribution.
3. Values are the set of lambda values for each key tuple.
   For instance say for the distribution youre considering needs s length tuple, therefore:
    (k1,k2....ks)_i => \lambda_i, where "i" is the "i^{th}" tuple and  "=>" association/mapping.
    This mapping must be generated before hand (pre-computed).
4. For distributions that need continous tuple values, tuple values must be discretized over a range of values.
    For instance, for normal distribution, mu can be discretized over mu_low and mu_high, with a step size of mu_step
    Similarly, for variance, sigma2 can be discretized over sigma2_low and sigma2_high, with a step size of sigma2_step
    This can be represented as (sample_mu,sample_sigma2)_i => \lambda_i, leading to a Python dict with n keys and n associated values.
    lambda_lookup = {
                        (sample_mu,sample_sigma2,mu_step,sigma2_step)_1 : \lambda_1, 
                        (sample_mu,sample_sigma2,mu_step,sigma2_step)_2 : \lambda_2,
                        .
                        .
                        .
                        (sample_mu,sample_sigma2,mu_step,sigma2_step)_n => \lambda_n
                     }

The ZKSNARK idea:

Verifier role
1. Verifier does the lambda computation and generate lambda_lookup a priori.
2. Verifier generates the pk,vk,compiled_circuit and settings for LambdaLookupMask.forward.
3. Verifier shares "(compiled_circuit,settings,pk,lambda_lookup)" publicly.

Prover role
1. Prover has their own local dataset "data" for which they will "estimate" the applicable "k_in_test = (k1,k2....ks)"
2. Prover uses the compiled_circuit and its associated pk obtained from the verifier and generates a proof pf for 
   nonce_appended_v_out, keys, values = LambdaLookupMask.forward(k_in_test)
3. The EZKL visibility for LambdaLookupMask.forward is set at (private,private,hashed) which means the proof does not 
   contain the raw or the hashed value of k_in_test. 
   This is important because, we do not want the Prover to leak sensitive parameters of their local dataset such as 
   number of features or number of records used to determine the test statistic.Since these could be the same as degrees 
   of freedom or the dataset mean or variances.

ZK Guarantees
Prover can prove that:
1. Prover used the "correct" logic to lookup lambda value. This is the logic determined by the Verifier itself contained 
   in (compiled_circuit,pk).
2. The lambda value determined by the Prover belongs to the lambda_lookup table provided by the Verifier.
3. Since the output visibility is hashed, and outputs contain the hash of keys and values. The Prover can prove that the 
   "correct" lambda_lookup table was used to lookup the associated values. 

Leak Protection of Prover Dataset Characteristics. 
1. The proof does not contain the raw or the hashed value of k_in_test because it was (private,private,hashed). 
   This is important because, we do not want the Prover to leak sensitive parameters of their local dataset such as number 
   of features or number of records used to determine the test statistic. Since these could be the same as degrees of 
   freedom or the dataset mean or variances.
2. The design of LambdaLookupMask.forward contains a nonce vector that is appended to the v_out to yeild the variable nonce_appended_v_out.
   nonce_vector is a randomly generated vector by the Prover that is concatenated with the final lambda result (i.e. the v_out variable)
   This prevents the Verifier from learning anything regarding the dataset characteristics. 
   Why is "noncing" important if we are already working with a hashed output visibility in EZKL?
   Lets analyze the security threat of the Prover dataset characteristics leaking when we dont apply "nonce_vector"
    - A malicious verifier can hash all the lambdas contained in lambda_lookup. The Verifier compares these hashes with the 
      output contained in the supplied proof by the Prover to determine a match. 
    - This implies that the associated key value of the matched hash corresponds to the parameter of the test statistic distribution.
      For example, if the test statistic follows chi2, this hack can be used to determine the degree of freedom of the Prover's data 
      which will lead to the number of records that the Prover consumed.

Important Caveats
1. Using this a Prover cannot prove that "k_in_test" was computed correctly from their private dataset.
2. To prove the correctness of "k_in_test", we would need to use an SMT that establishes the link between private Prover 
   data and the associated "k_in_test".
3. The LambdaLookupMask.forward outputs the hash(keys) and hash(values), therefore using this method for lambda_lookup 
   table size >=100-200 entries might make it less efficient.
4. We assume that the Prover dataset does not change. However, the same strategy will work when the dataset will change as well.
   Just that the integrity of "k_in_test" must be established through another new SMT.

"""

class LambdaLookupMask(nn.Module):

    def __init__(self, keys: torch.Tensor, values: torch.Tensor):
        super().__init__()
        self.register_buffer("keys", keys)
        self.register_buffer("values", values)


    def forward(self, k_in, mask, nonce_vector):
        sum_mask = mask.sum(dim=1, keepdim=True)         # should be 1
        k_rec = mask @ self.keys                         # [1, T]
        diff_tuple = k_in - k_rec                        # [1, T] should be 0
        v_out = mask @ self.values
        nonce_appended_v_out = torch.cat([v_out,nonce_vector],dim=1) # [1, D+n]
        return nonce_appended_v_out, sum_mask, diff_tuple


def make_unique_tuple_keys_values(N=5, T=2, D=1, low=0, high=10):
    seen = set()
    keys = []
    while len(keys) < N:
        tup = tuple(random.randint(low, high - 1) for _ in range(T))
        if tup not in seen:
            seen.add(tup)
            keys.append(tup)
    keys_tensor = torch.tensor(keys, dtype=torch.float32)
    values_tensor = torch.randn(N, D, dtype=torch.float32)

    return keys_tensor,values_tensor

def generate_nonce_vector(nonce_len=3):
    return torch.randn(1, nonce_len, dtype=torch.float32)

def choose_test_key(keys,N=5,T=2,):
    j = random.randrange(N)
    k_in = keys[j].view(1, T).clone()
    mask = torch.zeros((1, N), dtype=torch.float32)
    mask[0, j] = 1.0

    return k_in,mask

N=5 #no of lambda values, for discrete set of parameters.
#for instance for chi2, if you generate lambdas for degree of freedom k=1,2,3...10, then youll have N=10 lambda values.
T=2 #dimension of parameters for the chosen distribution
D=1 #dimension of lambda, ie.e 1 since lambda is a scalar
nonce_len=3


keys_tensor,values_tensor = make_unique_tuple_keys_values(N,T,D)
print("Generating keys and values")
print(keys_tensor)
print(values_tensor)
lambda_lookup_model = LambdaLookupMask(keys_tensor, values_tensor)

async def async_compile( data_path, compiled_model_path, witness_path):
    res = await ezkl.gen_witness(data_path, compiled_model_path, witness_path)
    return res


async def async_srs(settings_path):
    res = await ezkl.get_srs(settings_path)
    return res

ZKP_MODE=0
if "ZKP_MODE" in os.environ.keys():
    ZKP_MODE = int(os.environ["ZKP_MODE"])


if ZKP_MODE:
    k_in_test, mask_test = choose_test_key(keys_tensor, N, T)
    nonce_test = generate_nonce_vector(nonce_len)

    dummy_k = torch.zeros_like(k_in_test)
    dummy_mask = torch.zeros_like(mask_test)
    dummy_nonce = torch.zeros_like(nonce_test)
    torch.onnx.export(lambda_lookup_model, (dummy_k,dummy_mask,dummy_nonce), "./lambda_lookup_test.onnx",
                          input_names=["k_in","mask","nonce_vector"], output_names=["nonce_appended_v_out", "sum_mask", "diff_tuple"],
                          opset_version=17,
                          do_constant_folding=True, export_params=True)

    py_run_args_chi2_test = ezkl.PyRunArgs()
    py_run_args_chi2_test.input_visibility = "private"
    py_run_args_chi2_test.output_visibility = "hashed"
    py_run_args_chi2_test.param_visibility = "private"  # private by default
    py_run_args_chi2_test.logrows = 20
    py_run_args_chi2_test.input_scale = 10
    py_run_args_chi2_test.param_scale = 10

    res1 = ezkl.gen_settings("./lambda_lookup_test.onnx", "./settings_lambda_lookup_test.json", py_run_args=py_run_args_chi2_test)

    res2 = ezkl.compile_circuit("./lambda_lookup_test.onnx", "./lambda_lookup_test.compiled", "./settings_lambda_lookup_test.json")

    res3 = ezkl.setup("./lambda_lookup_test.compiled", "./lambda_lookup_test.vk", "./lambda_lookup_test.pk", )


    for i in range(2):
        k_in_test, mask_test = choose_test_key(keys_tensor, N, T)
        nonce_test = generate_nonce_vector(nonce_len)

        lambda_input_data = dict(input_data=[k_in_test.flatten().tolist(), mask_test.flatten().tolist(), nonce_test.flatten().tolist()])
        json.dump(lambda_input_data, open(f"./input_lambda_lookup_test_{i}.json", 'w'))

        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop = asyncio.new_event_loop()
        res4 = loop.run_until_complete(async_srs(f"./settings_lambda_lookup_test.json"))
        res5 = loop.run_until_complete(async_compile(f"./input_lambda_lookup_test_{i}.json", f"./lambda_lookup_test.compiled", f"./witness_lambda_lookup_test_{i}.json"))
        loop.close()

        res6 = ezkl.prove(f"./witness_lambda_lookup_test_{i}.json", f"./lambda_lookup_test.compiled", f"./lambda_lookup_test.pk", f"./lambda_lookup_test_{i}.pf", "single", )


else:
    k_in_test, mask_test = choose_test_key(keys_tensor, N, T)
    nonce_test = generate_nonce_vector(nonce_len)
    nonce_appended_v_out, sum_mask, diff_tuple = lambda_lookup_model.forward(k_in_test,mask_test,nonce_test)
    print("Testing now!")
    print(f"test key : {k_in_test}")
    print(f"test mask: {mask_test}")
    print(f"result with nonce vector appended out: {nonce_appended_v_out}")
    print(f"result sum mask (should always be 1): {sum_mask}")
    print(f"result difference tuple: {diff_tuple}")