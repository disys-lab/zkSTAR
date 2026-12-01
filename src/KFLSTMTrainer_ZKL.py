import csv

import torch
from scipy.stats import norm,chi2,ncx2
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset, Subset
import torch.optim as optim
import pandas as pd
from src.KFLSTMModel import KFLSTMModel
import uuid, datetime, os, yaml, time, math, pickle
from src.PredictionWrapper import PredictionWrapper
from src.HypothesisTest import HypothesisTest
from src.zkSNARK import *
import seaborn as sns
import matplotlib.pyplot as plt
from itertools import zip_longest



dist_train= False
scratch_dir = "/tmp/"
dist_comm = "file"

HEADER = '\033[95m'
OKBLUE = '\033[94m'
OKCYAN = '\033[96m'
OKGREEN = '\033[92m'
WARNING = '\033[93m'
FAIL = '\033[91m'
ENDC = '\033[0m'
BOLD = '\033[1m'
UNDERLINE = '\033[4m'

NLoopCounter = 0

if "DIST_TRAIN" in os.environ.keys():
    scratch_dir = os.environ["SCRATCH_DIR"]
    from mpi4py import MPI
    dist_train = True
    dist_comm = "scatter"
# torch.autograd.set_detect_anomaly(True)


class Trainer:
    """
    End-to-end training, evaluation, and zkSNARK proof orchestration for zkSTAR.

    Manages the full lifecycle of the KFLSTM model: loading config and data,
    training the EKF-LSTM sub-models, running the evaluation loop over the test
    set, orchestrating ezkl circuit setup and proof generation for both the
    prediction and hypothesis circuits, and logging results.

    Key environment variables (all optional with sensible defaults):
        D_VAL (int): DVAL interval — number of EKF steps accumulated per proof. Default 120.
        HYP_TEST_INT (int): Hypothesis test interval in timesteps. Default 128.
        GEN_PREDICTION_PROOFS (int): 0/1 flag to disable/enable prediction proof generation.
        GEN_HYPOTHESIS_PROOFS (int): 0/1 flag to disable/enable hypothesis proof generation.
        PRELOADED_PROOF_ROOT (str): Path to pre-existing VK/PK/settings artefacts.
            If set and the path exists, skips the ezkl setup phase.
        ALPHA (float): Significance level for the chi-squared hypothesis test. Default 0.005.
        NUM_THREADS (int): Number of PyTorch CPU threads.
        TRAIN_RATIO (float): Fraction of data used for training. Default 0.8.
        WRITE_WEIGHT_FILE (str): Path to save trained model weights.
        VECTORIZED (int): 0 to disable vectorized EKF covariance updates.
        DIAG_COV (int): If set, use diagonal-only covariance approximation.

    Args:
        config_file_name (str): Path to the YAML configuration file specifying
            dataset paths, sensor/state dictionaries, model hyperparameters, and
            result output directories.
        write_weight_file (str, optional): Override path for saving model weights.
            If None, falls back to WRITE_WEIGHT_FILE env var or a UUID-based filename.
    """

    def __init__(self,config_file_name,write_weight_file=None):

        self.exp_id = str(uuid.uuid4())

        if "NUM_THREADS" in os.environ.keys():
            torch.set_num_threads(int(os.environ["NUM_THREADS"]))

        self.lr = 1e-3
        self.la_mse = 1
        self.la_nll_r = 1
        self.la_nll_h = 1
        self.la_CPCT_cov = 1
        self.la_K = 1

        # self.start_test = 0
        # self.end_test = self.test_window
        # self.start_forecast = self.test_window
        # self.end_forecast = self.test_window+self.forecast_window
        self.num_steps = 1
        self.look_ahead = 1
        self.train_ratio = 0.8
        self.outputs = None
        self.k1 = 256

        if dist_train:
            self.comm = MPI.COMM_WORLD
            self.rank = self.comm.Get_rank()
            self.size = self.comm.Get_size()

        else:
            self.rank = 0
            self.size = 1
            self.comm = None

        self.format_string = "%Y-%m-%d %H:%M:%S" #%Y-%m-%d %H:%M:%S
        self.D = 120
        if "D_VAL" in os.environ.keys():
            self.D = int(os.environ["D_VAL"])

        self.HYPOTHESIS_TEST_INTERVAL = 128
        if "HYP_TEST_INT" in os.environ.keys():
            self.HYPOTHESIS_TEST_INTERVAL = int(os.environ["HYP_TEST_INT"])

        self.timestamped_proof_folder_name=True
        if "TIMESTAMPED_PROOF_FOLDER" in os.environ.keys():
            self.timestamped_proof_folder_name = int(os.environ["TIMESTAMPED_PROOF_FOLDER"])

        self.preloaded_proof_root = None
        if "PRELOADED_PROOF_ROOT" in os.environ.keys():
            self.preloaded_proof_root = os.environ["PRELOADED_PROOF_ROOT"]
            if self.preloaded_proof_root == "none":
                self.preloaded_proof_root = None

        if self.preloaded_proof_root is None or not os.path.exists(self.preloaded_proof_root):
            self.setup_prediction_snark = False
            self.setup_hypothesis_snark = False

        else:
            self.setup_prediction_snark = True
            self.setup_hypothesis_snark = True

        self.gen_prediction_proofs=True
        if "GEN_PREDICTION_PROOFS" in os.environ.keys():
            self.gen_prediction_proofs = int(os.environ["GEN_PREDICTION_PROOFS"])

        self.gen_hypothesis_proofs=True
        if "GEN_HYPOTHESIS_PROOFS" in os.environ.keys():
            self.gen_hypothesis_proofs = int(os.environ["GEN_HYPOTHESIS_PROOFS"])



        self.initial_time_stamp = 0
        self.start_timestamp = 0
        self.duration = 0
        self.attack_timestamp = 0
        self.attack_id = "normal"

        self.retain_graph = True
        self.train_mode = True

        self.processConfig(config_file_name)

        self.proof_path = self.result_folder_name

        self.shuffle = False
        self.vectorized = True
        if "VECTORIZED" in os.environ.keys() and not int(os.environ["VECTORIZED"]):
            self.vectorized= False

        self.diag_cov = 0
        self.minmaxscaler = True
        self.h_out_unroll = False

        if "HUNROLL" in os.environ.keys():
            self.h_out_unroll = True

        if "DIAG_COV" in os.environ.keys():
            self.diag_cov = int(os.environ["DIAG_COV"])

        if "SHUFFLE" in os.environ.keys():
            self.shuffle = True

        if "NUM_THREADS" in os.environ.keys():
            torch.set_num_threads(int(os.environ["NUM_THREADS"]))

        if "N_STEPS" in os.environ.keys():
            self.num_steps = int(os.environ["N_STEPS"])

        if "TRAIN_RATIO" in os.environ.keys():
            self.train_ratio = float(os.environ["TRAIN_RATIO"])
            

        if write_weight_file is not None:
            self.write_weight_file = write_weight_file
        elif "WRITE_WEIGHT_FILE" in os.environ.keys():
            self.write_weight_file = os.environ["WRITE_WEIGHT_FILE"]
        else:
            self.write_weight_file = self.exp_id+".pth"

        if "ALPHA" in os.environ.keys():
            self.alpha = float(os.environ["ALPHA"])
            self.original_alpha = float(os.environ["ALPHA"])
            self.perturbed_alpha = []
        else:
            self.alpha=0.005

        self.write_weight_file = os.path.join(self.result_root,self.write_weight_file)
        print(f"Weights being written to {self.write_weight_file}")

        self.initData(self.state_dict, self.measure_dict, self.data_file_name)
        self.prepareData()

        self.slice_len = len(self.train_data)
        self.local_slices = [0]

        self.dist_comm = dist_comm

        # Prepare empty tensors to hold the summed parameters on each rank
        self.grad_sum = None
        self.output_ezkl = None

        self.chi2_ul = 100
        if "CHI2_UL" in os.environ.keys():
            self.chi2_ul = float(os.environ["CHI2_UL"])

        self.chi2_num_points = self.chi2_ul
        if "CHI2_NUM_POINTS" in os.environ.keys():
            self.chi2_num_points = int(os.environ["CHI2_NUM_POINTS"])

        self.zkp_scale = 12
        if "ZKSNARK_SCALE" in os.environ.keys():
            self.zkp_scale = int(os.environ["ZKSNARK_SCALE"])

        self.prediction_setup_times_files = "prediction_setup_times_files.csv"
        self.hypothesis_setup_times_files = "hypothesis_setup_times_files.csv"

        self.prediction_prove_times_files = "prediction_prove_times_files.csv"
        self.hypothesis_prove_times_files = "hypothesis_prove_times_files.csv"

        self.svd_check_files = "svd_check_files.json"
        self.kcr_check_files = "kcr_check_files.json"

    def initData(self,state_dict,measure_dict,data_file_name):
        # state_dict = ["P1_PCV01Z", "P1_PCV02Z", "P1_LCV01Z", "P1_FCV01Z", "P1_FCV02Z", "P1_FCV03Z", "P1_PP04"]
        # #
        # measure_dict = ["P1_PIT01", "P1_PIT02", "P1_LIT01", "P1_FT01", "P1_FT02", "P1_FT03", "P1_TIT01", "P1_TIT02",
        #                 "P1_TIT03"]

        df = pd.read_csv(data_file_name, delimiter=',')
        self.assertTimeSynchrony(df)
        print(df[state_dict + measure_dict].columns)

        # get columns mentioned in state_dict and measure_dict in the respective order from pandas dataframe and convert to numpy
        self.raw_pd_df = df[state_dict + measure_dict].to_numpy()

        if self.train_mode:

            self.time_steps = int(self.raw_pd_df.shape[0] * self.td_frac)

            # extract only time_steps rows for training
            self.data = self.raw_pd_df[:self.time_steps, :]

        else:
            start_time = self.start_timestamp-self.initial_time_stamp
            end_time = self.start_timestamp + self.duration - self.initial_time_stamp
            self.test_window = self.duration

            self.data = self.raw_pd_df[start_time:end_time, :]

        self.scratch_dir = scratch_dir
        self.SD = len(state_dict)
        self.MD = len(measure_dict)

    def assertTimeSynchrony(self,df):
        start_time = datetime.datetime.fromtimestamp(self.start_timestamp).strftime("%m/%d/%Y %I:%M:%S %p")
        end_time = datetime.datetime.fromtimestamp(self.start_timestamp + self.duration).strftime("%m/%d/%Y %I:%M:%S %p")  #- self.initial_time_stamp


        date_range = pd.date_range(start=start_time, end=end_time, freq='s')

        formatted_series = date_range.strftime("%Y-%m-%d %H:%M:%S")

        time_series = pd.Series(formatted_series).iloc[:-1].reset_index(drop=True)

        start_timestamp = self.start_timestamp - self.initial_time_stamp
        end_timestamp = self.start_timestamp + self.duration - self.initial_time_stamp

        data_time = df["timestamp"].iloc[start_timestamp:end_timestamp].reset_index(drop=True)

        are_equal = time_series.equals(data_time)

        print(are_equal)

        print(data_time.head())

        print(time_series.head())

        return are_equal

    def prepareData(self):

        if self.minmaxscaler:
            self.scaler = MinMaxScaler()
            #self.data_scaled = self.data
            self.data_scaled = self.scaler.fit_transform(self.data)
            print(self.data_scaled.shape, self.data.shape)
        else:
            #self.data=self.data.to_numpy()
            self.data_max = self.data.max()
            self.data_min = self.data.min()
            self.data_scaled = (self.data - self.data_min) / (self.data_max - self.data_min)


        n_steps = self.num_steps


        ht, ht1, y = [], [], []
        for i in range(len(self.data_scaled) - n_steps):
            ht.append(self.data_scaled[i:i + n_steps])
            ht1.append(self.data_scaled[i + n_steps])

        ht = np.array(ht)
        ht1 = np.array(ht1)


        self.train_size = int(len(ht) * self.train_ratio)
        print(f"Train Size = {self.train_size}")
        self.ht_train, self.ht_test = ht[:self.train_size], ht[self.train_size:self.train_size+self.test_window]
        self.ht1_train, self.ht1_test = ht1[:self.train_size], ht1[self.train_size:self.train_size+self.test_window]

        self.ht_test = torch.FloatTensor(self.ht_test)
        self.ht1_test = torch.FloatTensor(self.ht1_test)


        self.ht_train = torch.FloatTensor(
            self.ht_train)  # .view(X_train.shape[0], time_step, input_size)  # Reshape to (samples, time_step, features)
        self.ht1_train = torch.FloatTensor(self.ht1_train)  # .view(X_train.shape[0], input_size)
        self.ht1_test = self.ht1_test.reshape(self.ht_test.shape[0], self.look_ahead, self.ht_test.shape[2])

        self.train_data = TensorDataset(self.ht_train, self.ht1_train)

        print(self.ht_test.shape,self.ht1_test.shape)

    def buildModel(self,load_weight_file=None):
        if load_weight_file is None or self.rank==0:
            os_f = self.SD
            os_q = sum([i + 1 for i in range(self.SD)])
            os_r = sum([i + 1 for i in range(self.MD)])

            self.model = KFLSTMModel( is_f=self.SD, is_q=self.SD, is_r=self.MD, os_f=os_f,
                                     os_q=os_q, os_r=os_r,
                                     hidden_size=self.num_LSTMhiddensize,
                                     num_layers=self.num_LSTMlayers,
                                     ff_hidden_size=self.num_FFhiddensize,
                                     lr=self.lr,
                                     la_mse=self.la_mse,
                                     la_nll_r=self.la_nll_r,
                                     la_nll_h=self.la_nll_h,
                                     la_CPCT_cov=self.la_CPCT_cov,
                                     la_K=self.la_K)

            if torch.cuda.is_available():
                # self.model = nn.DataParallel(self.model)
                self.model = self.model.to('cuda')  # Move the model to the GPU

        if load_weight_file is not None and self.rank == 0:
            print(f"Loading weights from file {load_weight_file}")
            self.loadModel(load_weight_file)

        elif "LOAD_WEIGHT_FILE" in os.environ.keys():
            weight_file = os.environ["LOAD_WEIGHT_FILE"]
            print(f"Loading weights from file {weight_file}")
            self.loadModel(weight_file)

        else:
            print(f"No load weight file specified, skipping...")

    def aggregateWeightsFile(self,i,epoch,model,comm):
        if dist_train:
            size = comm.Get_size()

            param_tensors = [param.detach().data for param in model.parameters()]

            param_sums = [torch.zeros_like(param) for param in param_tensors]
            print(f"{comm.Get_rank()} has finished slice {i} of epoch {epoch}")

            for param, param_sum in zip(param_tensors, param_sums):
                comm.Allreduce(param, param_sum, op=MPI.SUM)


            for param_sum in param_sums:
                param_sum /= size


            with torch.no_grad():
                for param, param_sum in zip(param_tensors, param_sums):
                    param.copy_(param_sum)
            rank = comm.Get_rank()

    def aggregateWeights(self,i,epoch,model,comm):
        if dist_train:
            size = comm.Get_size()
            rank = comm.Get_rank()

            param_tensors = [param.detach().data for param in model.parameters()]


            param_sums = [torch.zeros_like(param) for param in param_tensors]

            if self.dist_comm == "file":
                with open(f"{self.scratch_dir}/{rank}.pkl", "wb") as file:
                    pickle.dump(param_tensors, file)
                print(f"{comm.Get_rank()} has finished epoch {epoch}", flush=True)
                comm.Barrier()

                if rank == 0:
                    for r in list(range(size)):
                        weight_file = open(f"/{self.scratch_dir}/{r}.pkl", "rb")
                        param_tensors_returned = pickle.load(weight_file,)
                        for param, param_sum in zip(param_tensors_returned, param_sums):
                             param_sum += (param/size)

                    with open(f"/{self.scratch_dir}/avg_w.pkl", "wb") as file:
                        pickle.dump(param_sums, file)

                comm.Barrier()

                param_sums = pickle.load(open(f"/{self.scratch_dir}/avg_w.pkl", "rb"), )

            if self.dist_comm == "allreduce":

                for param, param_sum in zip(param_tensors, param_sums):
                    comm.Allreduce(param, param_sum, op=MPI.SUM)

                for param_sum in param_sums:
                    param_sum /= size

            if self.dist_comm == "scatter":
                gathered_params = comm.gather(param_tensors,root=0)
                if rank == 0:
                    for r in list(range(size)):
                        param_tensors_returned = gathered_params[r]
                        for param, param_sum in zip(param_tensors_returned, param_sums):
                             param_sum += (param/size)

                    scattered_params = [param_sums.copy() for r in list(range(size))]
                else:
                    scattered_params = None

                param_sums = comm.scatter(scattered_params,root=0)

            if self.dist_comm == "isend":
                req = comm.isend(param_tensors,dest=0)
                req.wait()

                if rank == 0:
                    for r in list(range(size)):
                        req = comm.irecv(source=r)
                        param_tensors = req.wait()
                        print(f"0 recieved weights from {r}",flush=True)
                        for param, param_sum in zip(param_tensors, param_sums):
                            param_sum += (param/size)

                    for r in list(range(size)):
                        req = comm.isend(param_sums,dest = r)
                        req.wait()

                req = comm.irecv(source=0)
                param_sums = req.wait()
                print(f"{rank} has recieved weights from 0",flush=True)


            with torch.no_grad():
                for param, param_sum in zip(param_tensors, param_sums):
                    param.copy_(param_sum)

    def aggregateGradients(self,slice_idx,epoch,optimizer,model,comm):
        if dist_train:
            size = comm.Get_size()
            rank = comm.Get_rank()

            if slice_idx>=0:

                curr_grad = [param.grad for param in model.parameters()]

            else:
                curr_grad = False


            avg_grad = [torch.zeros_like(param) for param in model.parameters()]

            #gather all gradients
            gathered_grads = comm.gather(curr_grad,root=0)
            if rank == 0:


                curr_weights = [param for param in model.parameters()]

                #calculate average of gradients at root=0
                for r in list(range(size)):
                    param_tensors_returned = gathered_grads[r]
                    if param_tensors_returned:
                        for param, param_sum in zip(param_tensors_returned, avg_grad):
                             if param is not None:
                                param_sum += (param)/(size)


                #set the gradients as average on root process
                with torch.no_grad():
                    for param, param_sum in zip(curr_weights, avg_grad):
                        param.grad = param_sum

                #take one step of optimizer
                optimizer.step()

                #scatter updated weights to everyone else
                updated_weights = [param.detach().data for param in model.parameters()]
                scattered_weights = [updated_weights.copy() for r in list(range(size))]
            else:
                scattered_weights = None

            #recieve updated weights
            updated_recieved_weights = comm.scatter(scattered_weights,root=0)

            # Extract model parameters as a list of tensors
            curr_weights_detached = [param.detach().data for param in model.parameters()]

            #set updated weights
            with torch.no_grad():
                for param, param_sum in zip(curr_weights_detached, updated_recieved_weights):
                    param.copy_(param_sum)

        else:
            optimizer.step()

    def accumulateGradientsLocal(self,num_slices):


        curr_grad = [param.grad for param in self.model.parameters()]

        #update running sum of gradients
        for param, param_sum in zip(curr_grad, self.grad_sum):
            param_sum += (param/num_slices)

        self.optimizer.step()

    def train(self):

        batch_size = self.batch_size
        learning_rate = self.lr

        num_epochs = self.num_epoch

        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)

        for epoch in range(num_epochs):
            if self.rank == 0:
                num_slices = len(self.train_data) // self.k1

                if len(self.train_data) % self.k1 != 0:
                    num_slices += 1  # Add an extra slice for remaining samples

                num_pad = 0
                if num_slices % self.size != 0:
                    num_pad = math.ceil(num_slices / self.size) * self.size - num_slices


                slice_indices = np.arange(num_slices)

                np.random.shuffle(slice_indices)

                slice_indices = np.pad(slice_indices, (0, num_pad), 'constant', constant_values=(-1))

                slices_per_rank = np.array_split(slice_indices, self.size)
                max_slices = max([len(slice_list) for slice_list in slices_per_rank])
            else:
                slices_per_rank = None
                max_slices = 0

            if dist_train:
                self.max_slices = self.comm.bcast(max_slices,root=0)
                self.local_slices = self.comm.scatter(slices_per_rank, root=0)

                print(f"Rank {self.rank} received slice indices: {self.local_slices}")
            else:
                print(slices_per_rank[0])
                self.local_slices = slices_per_rank[0]

            self.slice_len = self.k1

            for slice_idx in self.local_slices:
                if slice_idx>=0:

                    start_idx = slice_idx * self.slice_len
                    end_idx = (slice_idx + 1) * self.slice_len

                    if end_idx > len(self.train_data):
                        end_idx = len(self.train_data)

                    subset = Subset(self.train_data, list(range(start_idx, end_idx)))
                    train_loader = DataLoader(subset, batch_size=batch_size, shuffle=self.shuffle)

                    #print(f"Rank {self.rank} is processing slice {slice_idx}, len slice{len(train_loader)}, (end_idx-start_idx){self.slice_len}")

                    states = [[None,None,None,None]]

                    # self.model.P = self.model.m * torch.diagflat(torch.ones(self.model.is_f, 1))

                    P = torch.tril(torch.randn(self.model.is_f, self.model.is_f))
                    self.model.P = torch.matmul(P, P.T)

                    for i, (inputs, labels) in enumerate(train_loader):
                        if self.h_out_unroll:
                            if i % self.slice_len == 0:
                                self.model.h_out = inputs[:, :, :self.SD]
                            h = self.model.h_out.clone()
                        else:
                            h = inputs[:, :, :self.SD]

                        y = inputs[:, :, self.SD:self.SD + self.MD]

                        states.append([self.model.P.clone(), inputs.clone(), labels.clone(), self.model.h_out.clone()])

                        if torch.cuda.is_available():
                            h = h.to("cuda")
                            y = y.to("cuda")

                        if self.vectorized:
                            outputs = self.model.forward_train(h, y)
                            # if torch.cuda.is_available():
                            #     outputs = self.model.forward_par_gpu(h,y)
                            # else:
                            #     outputs = self.model.forward_par(h, y)
                        else:
                            outputs = self.model.forward_one_step(h, y)


                        # print(f"skip{i}")
                        loss = 0
                        if (i + 1) % self.slice_len == 0:
                            self.optimizer.zero_grad()
                            avg_loss = 0
                            #outputs,targets,delta_h,delta_y,cov_h_list,cov_r_list,K
                            loss, mse, nll_r, nll_h = self.model.loss_func(outputs[0], labels[:, :self.SD], outputs[1],
                                                                           outputs[2], outputs[3], outputs[4], outputs[5], outputs[6])
                            avg_loss = avg_loss + (loss.item())
                            #backprop last module (keep graph only if they ever overlap)
                            start = time.time()
                            loss.backward(retain_graph=self.retain_graph)
                            for j in range(self.slice_len - 1):
                                state_id = self.slice_len - 2 - j
                                # print(j,state_id, len(states))
                                if states[state_id][0] is None:
                                    break

                                inputs = states[state_id][1]
                                labels = states[state_id][2]

                                if self.h_out_unroll:
                                    h = states[state_id][3].detach()
                                else:
                                    h = inputs[:, :, :self.SD]

                                # h = inputs[:, :, :self.SD]
                                y = inputs[:, :, self.SD:self.SD + self.MD]

                                # print(state_id, state_id + 1,h.shape,y.shape)
                                self.model.P = states[state_id][0].detach()  # .clone()

                                if self.vectorized:
                                    outputs = self.model.forward_train(h, y)
                                else:
                                    outputs = self.model.forward_one_step(h, y)

                                loss, mse, nll_r, nll_h = self.model.loss_func(outputs[0], labels[:, :self.SD], outputs[1],
                                                                               outputs[2], outputs[3],
                                                                               outputs[4],outputs[5], outputs[6])
                                avg_loss = avg_loss + (loss.item())
                                loss.backward(retain_graph=self.retain_graph)

                                #print(f" sub_epoch :{j}/{self.slice_len}, Time: {time.time() - start} Avg Loss: {avg_loss:.4f}", flush=True)
                            avg_loss = avg_loss/(self.slice_len)
                            print(f" epoch :{epoch}, Time: {time.time() - start} Total Loss: {avg_loss:.4f}",flush=True)

                            # if not dist_train:
                            #     self.optimizer.step()

                            #self.accumulateGradientsLocal(len(self.local_slices))
                            del states
                            states = [[None, None, None, None]]

                            P = torch.tril(torch.randn(self.model.is_f, self.model.is_f))
                            self.model.P = torch.matmul(P, P.T)

                # if not dist_train:
                self.aggregateGradients(slice_idx, epoch, self.optimizer, self.model, self.comm)

            #self.aggregateWeights(0,epoch,self.model, self.comm)
            if self.rank == 0:
                print(f'Epoch [{epoch + 1}/{num_epochs}] completed',flush=True)

    def train_one_shot(self):
        num_epochs = self.num_epoch
        batch_size = self.batch_size
        learning_rate = 1e-3

        train_data = TensorDataset(self.ht_train, self.ht1_train)
        train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=self.shuffle)

        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        for epoch in range(num_epochs):
            for i, (inputs, labels) in enumerate(train_loader):

                optimizer.zero_grad()

                h = inputs[:, :, :self.SD]
                y = inputs[:, :, self.SD:self.SD + self.MD]
                if torch.cuda.is_available():
                    h = h.to("cuda")
                    y = y.to("cuda")
                # self.model.P = torch.randn(h.shape[0], self.model.is_f, self.model.is_f)
                outputs = self.model.forward_train(h, y)
                loss = self.model.loss_func(outputs[0], labels[:, :self.SD], outputs[1], outputs[2], outputs[3], outputs[4])
                loss.backward()
                optimizer.step()

                print(f'Epoch [{epoch + 1}/{num_epochs}], Loss: {loss.item():.4f}')

    #######################################################
    def testHorizon(self):
        h = self.ht_test[:, :, :self.SD]
        if self.h_out_unroll:
            self.h_out = self.ht_test[:, :, :self.SD]
        else:
            h = self.ht_test[:, :, :self.SD]
        y = self.ht_test[:, :, self.SD:self.SD + self.MD]

        print(h.shape, y.shape)

        if self.vectorized:
            self.outputs = self.model.forward_step_by_step(h, y)
        else:
            self.outputs = self.model.forward_one_step(h, y)
        #self.outputs = self.model(h, y)
        delta_y = self.outputs[2]
        h_pred = self.outputs[1]
        h_forecast = self.outputs[0]
        h_gt = self.ht1_test[:, :, :self.SD]
        y_gt = self.ht1_test[:, :, self.SD:self.SD + self.MD].detach().numpy()

        delta_y_pred = delta_y.detach().numpy().reshape(delta_y.shape[0],self.MD)
        h_pred = h_pred.detach().numpy().reshape(h_pred.shape[0], self.SD)
        h_forecast = h_forecast.detach().numpy().reshape(h_forecast.shape[0], self.SD)
        h_gt = h_gt.detach().numpy().reshape(h_gt.shape[0], self.SD)

        h_pred_with_y = np.concatenate((h_pred, y_gt.reshape(y_gt.shape[0], self.MD)), axis=1)
        h_forecast_with_y = np.concatenate((h_forecast, y_gt.reshape(y_gt.shape[0], self.MD)), axis=1)
        h_gt_with_y = np.concatenate((h_gt, y_gt.reshape(y_gt.shape[0], self.MD)), axis=1)

        # # # Inverse transform the predictions to get the original scale
        h_pred = self.scaler.inverse_transform(h_pred_with_y)
        h_forecast = self.scaler.inverse_transform(h_forecast_with_y)
        h_test = self.scaler.inverse_transform(h_gt_with_y)  # Reshape y_test to a 2D array


        for i in range(self.SD):
            plt.plot(h_test[:, i], label='Actual')
            plt.plot(h_pred[:, i], label='Predicted')
            plt.plot(h_forecast[:, i], label='Forecast')
            plt.plot(delta_y_pred[:,i], label="Residual")
            #plt.plot(h_pred[:, i] - h_test[:,i], label='Predicted-Actual')
            plt.title(f"Feature {i}")
            plt.legend()
            filename = os.path.join(self.result_root,f"{i}_feature_test.pdf")
            plt.savefig(filename)
            plt.close()

    def forecastHorizon(self, only_setup=False):
        
        original_attack_start_time = self.start_timestamp

        D = 120
        if "D_VAL" in os.environ.keys():
            D = int(os.environ["D_VAL"])

        forecast_length = self.ht_test.shape[0]
        forecast_epochs = int(forecast_length/D)

        if only_setup:
            forecast_epochs = 1

        alarm_list = []
        T_res_list = []
        UCL_list = []
        SVD_check_list = []
        KCR_check_list = []

        svd_results = {}
        kcr_results = {}

        prediction_period_times = {}
        hypothesis_period_times = {}

        xticks = []

        prediction_path = os.path.join(self.proof_root,"proof","prediction")
        hypothesis_path = os.path.join(self.proof_root,"proof","hypothesis")
        os.makedirs(prediction_path, exist_ok=True)
        os.makedirs(hypothesis_path, exist_ok=True)

        #temporal coherence proof paths
        prediction_model_path = os.path.join(prediction_path,'network.onnx')
        prediction_compiled_model_path = os.path.join(prediction_path,'network.compiled')
        prediction_pk_path = os.path.join(prediction_path,'test.pk')
        prediction_vk_path = os.path.join(prediction_path,'test.vk')
        prediction_settings_path = os.path.join(prediction_path,'settings.json')

        #statistical consistency proof paths
        hypothesis_model_path = os.path.join(hypothesis_path,'network.onnx')
        hypothesis_compiled_model_path = os.path.join(hypothesis_path,'network.compiled')
        hypothesis_pk_path = os.path.join(hypothesis_path,'test.pk')
        hypothesis_vk_path = os.path.join(hypothesis_path,'test.vk')
        hypothesis_settings_path = os.path.join(hypothesis_path,'settings.json')

        df = self.MD

        prediction_model = PredictionWrapper(self.model, self.SD, self.MD, self.ht_test,D)
        hypothesis_model = HypothesisTest(D, self.SD, self.MD, self.chi2_ul, self.chi2_num_points, self.alpha)

        prediction_model.eval()
        hypothesis_model.eval()

        py_run_args_predict = ezkl.PyRunArgs()
        py_run_args_predict.input_visibility = "hashed"
        py_run_args_predict.output_visibility = "hashed"
        py_run_args_predict.param_visibility = "private"  # private by default
        py_run_args_predict.logrows = 20
        py_run_args_predict.input_scale = self.zkp_scale
        py_run_args_predict.param_scale = self.zkp_scale

        py_run_args_hypothesis = ezkl.PyRunArgs()
        py_run_args_hypothesis.input_visibility = "hashed"
        py_run_args_hypothesis.output_visibility = "public"
        py_run_args_hypothesis.param_visibility = "private"  # private by default
        py_run_args_hypothesis.logrows = 20
        py_run_args_hypothesis.input_scale = self.zkp_scale
        py_run_args_hypothesis.param_scale = self.zkp_scale

        dy = torch.zeros(1, 1, self.MD+1,)
        CPCT_cov = torch.zeros(1, self.MD, self.MD+1, )
        if self.D==1:
            prediction_model.forward = prediction_model.forward1

        elif self.D==2:
            prediction_model.forward = prediction_model.forward2

        elif self.D==4:
            prediction_model.forward = prediction_model.forward4

        elif self.D==8:
            prediction_model.forward = prediction_model.forward8

        elif self.D==16:
            prediction_model.forward = prediction_model.forward16

        elif self.D==32:
            prediction_model.forward = prediction_model.forward32

        elif self.D==64:
            prediction_model.forward = prediction_model.forward64

        for period in range(forecast_epochs):

            period_start = period*D

            prediction_model.period_start = period_start

            self.start_timestamp = original_attack_start_time + period_start

            prediction_period_data_path = os.path.join(prediction_path,f'input_{period}.json')
            prediction_witness_path = os.path.join(prediction_path,f'witness_{period}.json')
            prediction_period_proof_path = os.path.join(prediction_path,f'test_{period}.pf')
            hypothesis_period_data_path = os.path.join(hypothesis_path,f'input_{period}.json')
            hypothesis_witness_path = os.path.join(hypothesis_path,f'witness_{period}.json')
            hypothesis_period_proof_path = os.path.join(hypothesis_path,f'test_{period}.pf')

            _nonce = crypto_nonce if os.environ.get("CSPRNG", "1") != "0" else torch.randn

            nonce_h = _nonce(1, 1, 1)
            nonce_KCR_status = _nonce(1, 1, 1)
            nonce_dy = _nonce(1, 1, 1)
            nonce_P = _nonce(1, self.SD,1)
            nonce_CPCT_cov = _nonce(1,self.MD,1)
            nonce_kalman_diff = _nonce(1,1,self.SD)
            nonce_kalman_threshold = _nonce(1,1,self.SD)

            nonce_y = _nonce(D,1,1)
            nonce_jac_fh = _nonce(D, self.SD, 1)
            nonce_jac_Ch = _nonce(D, self.SD, 1)
            nonce_Kt = _nonce(D, self.MD, 1)

            if period == 0:
                h = self.ht_test[period_start:period_start + 1, :, :self.SD].reshape(1, 1, self.SD)
                h = h.reshape(1, 1, self.SD)
                h = torch.cat([h, nonce_h], dim=2)

                P = self.model.P.reshape(1, self.model.is_f, self.model.is_f)
                P = torch.cat([P, nonce_P], dim=2)

                KCR_status = torch.tensor([1.0]).reshape(1,1,1)
                KCR_status = torch.cat([KCR_status,nonce_KCR_status],dim=2)

            else:
                prev_prediction_witness_path = os.path.join(prediction_path, f'witness_{period - 1}.json')
                h, P, dy, CPCT_cov, KCR_status, KCR_status_array, kalman_diff_array, kalman_threshold_array = extract_state_estimate(self.SD, self.MD,  prev_prediction_witness_path,)
                kcr_results[period_start] = {"kalman_status": KCR_status_array, "kalman_diff": kalman_diff_array,"kalman_threshold": kalman_threshold_array}

            h_without_nonce = h.clone()[0:1,:,:self.SD]
            prediction_model.forward_yield_jacobians(h_without_nonce)

            y = self.ht_test[period_start:period_start + D, :, self.SD:self.SD + self.MD].reshape(D, 1, self.MD)
            jac_fh = torch.stack(prediction_model.jac_fh).reshape(D, self.SD, self.SD)
            jac_Ch = torch.stack(prediction_model.jac_Ch).reshape(D, self.SD, self.MD)
            Kt = torch.stack(prediction_model.Kt).reshape(D, self.MD, self.SD)

            y = torch.cat([y,nonce_y],dim=2)
            jac_fh = torch.cat([jac_fh, nonce_jac_fh], dim=2)
            jac_Ch = torch.cat([jac_Ch, nonce_jac_Ch], dim=2)
            Kt = torch.cat([Kt, nonce_Kt], dim=2)

            reset_residual = period_start > 0 and ((period - 1) * D) % self.HYPOTHESIS_TEST_INTERVAL == 0
            if reset_residual:
                dy = torch.cat([torch.zeros((1,1,self.MD)),_nonce(1,1,1)],dim=2)
                CPCT_cov = torch.cat([torch.zeros((1,self.MD,self.MD)),_nonce(1,self.MD,1)],dim=2)

            dump_state_estimate(h,P,dy,CPCT_cov,y,jac_fh,jac_Ch,Kt,KCR_status,nonce_h,nonce_P,nonce_dy,nonce_CPCT_cov,nonce_KCR_status,nonce_kalman_diff,nonce_kalman_threshold,prediction_period_data_path,reset_residual)

            if not only_setup:
                print_section_header(f"Period={period}")
            else:
                print_section_header(f"Setting Up Prediction zkSNARK")
            if not self.setup_prediction_snark:
                prediction_model_export_time,prediction_settings_generation_time,prediction_compile_circuit_time,prediction_circuit_setup_time = setup_prediction_zksnark(   h,P,dy,CPCT_cov,y,jac_fh,jac_Ch,Kt,KCR_status,
                                                                                                                                                                             nonce_h,nonce_P,nonce_dy,nonce_CPCT_cov,nonce_KCR_status,nonce_kalman_diff,nonce_kalman_threshold,
                                                                                                                                                                             prediction_model,
                                                                                                                                                                             prediction_model_path,
                                                                                                                                                                             prediction_settings_path,
                                                                                                                                                                             prediction_compiled_model_path,
                                                                                                                                                                             prediction_vk_path,
                                                                                                                                                                             prediction_pk_path,
                                                                                                                                                                             py_run_args_predict,prediction_period_data_path
                                                                                                                                                                         )
                file_name = os.path.join(self.result_root, self.prediction_setup_times_files)
                dump_setup_timing_csv(file_name,prediction_model_export_time,prediction_settings_generation_time,prediction_compile_circuit_time,prediction_circuit_setup_time)
                self.setup_prediction_snark = True

            if not only_setup:
                print_section_header(f"GeneratingProofs={period}")

            dy, CPCT_cov, KCR_status, prediction_witness_generation_time,prediction_proving_time = generate_prediction_zksnark(prediction_period_data_path,
                                                       prediction_settings_path,
                                                       prediction_compiled_model_path,
                                                       prediction_witness_path,
                                                       prediction_period_proof_path,
                                                       prediction_pk_path,
                                                       gen_proof=self.gen_prediction_proofs
                                                       )
            prediction_period_times[period] = {}
            prediction_period_times[period]["witness_generation_time"] = prediction_witness_generation_time
            prediction_period_times[period]["proving_time"] = prediction_proving_time

            if not only_setup:
                print(f"Residual at {period}: {dy}")
                print(f"Residual covariance at {period}: {CPCT_cov}")

            if ((period_start ) % self.HYPOTHESIS_TEST_INTERVAL == 0 and period>0) or only_setup:
                xticks.append(str(datetime.datetime.fromtimestamp(self.start_timestamp).strftime("%H:%M:%S")))

                #print_section_header(f"HypothesisTestPeriod={period}")
                if not only_setup:
                    print_section_header(f"Period={period}")
                else:
                    print_section_header(f"Setting Up Hypothesis zkSNARK")

                U_tensor, S_tensor, Vh_tensor = torch.linalg.svd(torch.tensor(CPCT_cov).reshape(self.MD,self.MD+1)[:,:self.MD],full_matrices=True)
                S_tensor = torch.reciprocal(S_tensor)
                S_tensor = torch.pow(S_tensor, 1 / 2)
                S_tensor = torch.diag(S_tensor)

                nonce_U = _nonce(self.MD, 1)
                nonce_S = _nonce(self.MD, 1)

                U_tensor = torch.cat([U_tensor,nonce_U],dim=1)
                S_tensor = torch.cat([S_tensor,nonce_S],dim=1)

                dump_hypothesis_test_inputs(dy,CPCT_cov,U_tensor,S_tensor,KCR_status,hypothesis_period_data_path)

                if not self.setup_hypothesis_snark:
                    hypothesis_model_export_time,hypothesis_settings_generation_time,hypothesis_compile_circuit_time,hypothesis_circuit_setup_time = setup_hypothesis_zksnark(dy,CPCT_cov,U_tensor,S_tensor,KCR_status,
                                             hypothesis_model,
                                             hypothesis_model_path,
                                             hypothesis_settings_path,
                                             hypothesis_compiled_model_path,
                                             hypothesis_vk_path,
                                             hypothesis_pk_path,
                                             py_run_args_hypothesis,
                                             )
                    file_name = os.path.join(self.result_root, self.hypothesis_setup_times_files)
                    dump_setup_timing_csv(file_name, hypothesis_model_export_time,hypothesis_settings_generation_time,hypothesis_compile_circuit_time,hypothesis_circuit_setup_time)
                    self.setup_hypothesis_snark = True

                    if only_setup:
                        svd_tol = float(os.environ.get("MAX_SVD_TOL") or 0.1)
                        kcr_tol = float(os.environ.get("MAX_KCR_TOL") or 0.1)
                        open(os.path.join(self.proof_root, "proof",f"tol.svd={svd_tol}.kcr={kcr_tol}"), "w").close()
                        break

                if not only_setup:
                    hypothesis_witness_generation_time,hypothesis_proving_time = generate_hypothesis_zksnark(
                        hypothesis_period_data_path,
                        hypothesis_settings_path,
                        hypothesis_compiled_model_path,
                        hypothesis_witness_path,
                        hypothesis_period_proof_path,
                        hypothesis_pk_path,
                        gen_proof=self.gen_hypothesis_proofs
                    )
                    hypothesis_period_times[period] = {}
                    hypothesis_period_times[period]["witness_generation_time"] = hypothesis_witness_generation_time
                    hypothesis_period_times[period]["proving_time"] = hypothesis_proving_time

                    if self.gen_hypothesis_proofs:
                        #alpha_output,alarm_status_output,SVD_check_output,KCR_check_output,cs_test_stat,p_value = extract_hypothesis_test_outputs(hypothesis_witness_path)
                        alarm_status_output, SVD_check_output, KCR_check_output, cs_test_stat,svd_diff_output,svd_threshold_output = extract_hypothesis_test_outputs(hypothesis_period_proof_path) #hypothesis_witness_path
                    else:
                        alarm_status_output, SVD_check_output, KCR_check_output, cs_test_stat, svd_diff_output, svd_threshold_output = extract_hypothesis_test_outputs(hypothesis_witness_path,gen_proof=self.gen_hypothesis_proofs)  # hypothesis_witness_path
                    print(f"alarm_status:{alarm_status_output}")
                    print(f"SVD_check_pass:{SVD_check_output}")
                    print(f"KCR_hyp_status:{KCR_check_output}")
                    print(f"KCR_pred_status:{KCR_status}")
                    print(f"CS_Test_Stat:{cs_test_stat}")

                    svd_results[period_start] = {"svd_status":SVD_check_output,"svd_diff":svd_diff_output,"svd_threshold":svd_threshold_output}

                    alarm_list.append(int(alarm_status_output[0]))
                    T_res_list.append(float(cs_test_stat[0]))
                    UCL = chi2.ppf(1-self.alpha,df=self.MD)
                    UCL_list.append(UCL)
                    SVD_check_list.append(int(SVD_check_output[0]))
                    KCR_check_list.append(int(KCR_check_output[0]))

        file_name = os.path.join(self.result_root, self.prediction_prove_times_files)
        dump_proving_times(file_name, prediction_period_times)

        file_name = os.path.join(self.result_root, self.hypothesis_prove_times_files)
        dump_proving_times(file_name, hypothesis_period_times)

        file_name = os.path.join(self.result_root, self.svd_check_files)
        dump_check_results(file_name,svd_results)

        file_name = os.path.join(self.result_root, self.kcr_check_files)
        dump_check_results(file_name,kcr_results)

        if not only_setup:
            self.plot(xticks,T_res_list,UCL_list,alarm_list,SVD_check_list,KCR_check_list,mode="ZKP")

        self.start_timestamp = original_attack_start_time

    def forecastHorizonNonZKP(self):

        original_attack_start_time = self.start_timestamp

        D = 120
        if "D_VAL" in os.environ.keys():
            D = int(os.environ["D_VAL"])

        forecast_length = self.ht_test.shape[0]
        forecast_epochs = int(forecast_length / D)

        alarm_list = []
        T_res_list = []
        UCL_list = []
        SVD_check_list = []
        KCR_check_list = []

        xticks = []

        df = self.MD

        h = self.ht_test[0:0 + 1, :, :self.SD].reshape(1, 1, self.SD)
        P = self.model.P.reshape(1, self.model.is_f, self.model.is_f)

        dy = torch.zeros(1, 1, self.model.is_r, )
        CPCT_cov = torch.zeros(1, self.model.is_r, self.model.is_r, )

        prediction_model = PredictionWrapper(self.model, self.SD, self.MD, self.ht_test, D)
        hypothesis_model = HypothesisTest(D, self.SD, self.MD, self.chi2_ul, self.chi2_num_points, self.alpha,"NonZKP")

        prediction_model.eval()
        hypothesis_model.eval()

        for period in range(forecast_epochs):

            period_start = period * D

            prediction_model.period_start = period_start

            self.start_timestamp = original_attack_start_time + period_start

            prediction_model.forward_yield_jacobians(h)

            #print(f"----------------------Period={period}---------------------------------")
            print_section_header(f"Non zkSNARK Period={period}")
            y = self.ht_test[period_start:period_start + 1, :, self.SD:self.SD + self.MD].reshape(1, 1, self.MD)
            jac_fh = prediction_model.jac_fh[0]
            jac_Ch = prediction_model.jac_Ch[0]
            Kt = prediction_model.Kt[0]

            reset_residual = period_start > 0 and ((period - 1) * D) % self.HYPOTHESIS_TEST_INTERVAL == 0
            if reset_residual:
                dy = torch.zeros(1, 1, self.model.is_r)
                CPCT_cov = torch.zeros(1, self.model.is_r, self.model.is_r)

            h,P, dy, CPCT_cov, KCR_status = prediction_model.forward_Dloop(h,P,dy,CPCT_cov,)

            print(f"Residual at {period}: {dy}")
            print(f"Residual covariance at {period}: {CPCT_cov}")

            U_tensor, S_tensor, Vh_tensor = torch.linalg.svd(torch.tensor(CPCT_cov).reshape(self.MD, self.MD),full_matrices=True)

            S_tensor = torch.reciprocal(S_tensor)

            S_tensor = torch.pow(S_tensor,1/2)

            S_tensor = torch.diag(S_tensor)

            if (period_start) % self.HYPOTHESIS_TEST_INTERVAL == 0 and period > 0:
                xticks.append(str(datetime.datetime.fromtimestamp(self.start_timestamp).strftime("%H:%M:%S")))
                alarm_status_output, SVD_check_output, KCR_check_output, cs_test_stat,_,_ = hypothesis_model.forward(dy, CPCT_cov, U_tensor, S_tensor, KCR_status)
                #alpha_output, alarm_status_output, SVD_check_output, KCR_check_output, cs_test_stat, p_value = hypothesis_model.forward(dy,CPCT_cov,U_tensor,S_tensor,xs,cdf_values,KCR_status)

                print(f"alarm_status:{alarm_status_output}")
                #print(f"alpha: {alpha_output}")
                print(f"SVD_check_pass:{SVD_check_output}")
                print(f"KCR_check_pass:{KCR_check_output}")
                print(f"CS_Test_Stat:{cs_test_stat}")
                #print(f"PValue:{p_value}")

                #alpha_list.append(alpha_output.item())
                alarm_list.append(alarm_status_output.item())
                #p_value_list.append(p_value.item())
                T_res_list.append(cs_test_stat.item())
                UCL = chi2.ppf(1 - self.alpha,df=self.MD)
                UCL_list.append(UCL)
                SVD_check_list.append(SVD_check_output.item())
                KCR_check_list.append(KCR_check_output.item())

                dy = torch.zeros(1, 1, self.model.is_r, )
                CPCT_cov = torch.zeros(1, self.model.is_r, self.model.is_r, )

        print(f"{forecast_epochs},{D},{self.HYPOTHESIS_TEST_INTERVAL}")
        self.plot(xticks, T_res_list, UCL_list, alarm_list, SVD_check_list,KCR_check_list, mode="Non-ZKP")

    def saveModel(self,weight_file):
        if self.rank==0:
            torch.save(self.model.state_dict(), weight_file)

    def loadModel(self,weight_file):
        self.model.load_state_dict(torch.load(weight_file),strict=False)
        self.model.eval()

    def create_timestamped_folder(self,root,proof_root):

        #get the current timestamp in a suitable format
        timestamp = datetime.datetime.now().strftime("%Y%m%d%H%M%S")

        result_folder_name = f"{timestamp}-{self.exp_id}-{self.D}-{self.HYPOTHESIS_TEST_INTERVAL}"

        #create the folder name with the timestamp
        full_result_folder_name = os.path.join(root, result_folder_name)
        if not os.path.exists(full_result_folder_name) and self.rank == 0:
            os.makedirs(full_result_folder_name)

        #create the proof folders if it doesn't exist
        if proof_root != root:
            if self.preloaded_proof_root is None:
                if self.timestamped_proof_folder_name:
                    full_proof_folder_name = os.path.join(proof_root, result_folder_name)
                else:
                    full_proof_folder_name = proof_root
                if not os.path.exists(full_proof_folder_name) and self.rank==0:
                    os.makedirs(full_proof_folder_name)
            else:
                print(f"Ignoring config proof_root:{proof_root}, using preloaded_proof_root:{self.preloaded_proof_root}")
                full_proof_folder_name = self.preloaded_proof_root

        else:
            full_proof_folder_name = full_result_folder_name

        return full_result_folder_name, result_folder_name, full_proof_folder_name

    def read_yaml_data(self,yaml_file):
        """Reads data from a YAML file.

        Args:
          yaml_file: The path to the YAML file.

        Returns:
          A dictionary containing the data from the YAML file.
        """

        with open(yaml_file, 'r') as f:
            data = yaml.safe_load(f)
        return data

    def processConfig(self,config_file):
        if "TEST_MODE" in os.environ.keys():
            self.train_mode = False
        #read the data from the YAML file
        data = self.read_yaml_data(config_file)

        # Extract the lists and string from the data
        self.state_dict = data['state_dict']
        self.measure_dict = data['measure_dict']
        self.data_file_name = data['data_file_name']
        self.test_window = data['test_window']
        self.forecast_window = data['forecast_window']
        self.td_frac = data['training_data_fraction']
        self.num_LSTMhiddensize = data["LSTMhiddensize"]
        self.num_FFhiddensize = data["FFhiddensize"]
        self.num_LSTMlayers = data["LSTMlayers"]
        self.num_epoch = data["num_epoch"]
        self.batch_size = data["batch_size"]
        self.lr = float(data["lr"])
        self.la_mse = float(data["la_mse"])
        self.la_nll_r = float(data["la_nll_r"])
        self.la_nll_h = float(data["la_nll_h"])
        self.la_CPCT_cov = float(data["la_CPCT_cov"])
        self.la_K = float(data["la_K"])
        self.k1 = int(data["lookback_bptt"])
        result_root = data["result_root"]
        self.type = data['type']

        if "proof_root" in data.keys():
            proof_root = data["proof_root"]
        else:
            proof_root = result_root

        if not self.train_mode:
            print(str(data["init_time"]),str(data["start_time"]),data["duration"])
            self.initial_time_stamp = int(time.mktime(datetime.datetime.strptime(str(data["init_time"]), self.format_string).timetuple()))
            self.start_timestamp =  int(time.mktime(datetime.datetime.strptime(str(data["start_time"]), self.format_string).timetuple()))
            self.attack_timestamp = int(time.mktime(datetime.datetime.strptime(str(data["attack_start_time"]), self.format_string).timetuple()))
            print(self.attack_timestamp)
            self.attack_id = str(data["attack_id"])

            self.duration = int(data["duration"])
            self.attack_duration = int(data["attack_duration"])
            print(self.initial_time_stamp,self.start_timestamp)


        self.result_root, self.result_folder_name, self.proof_root = self.create_timestamped_folder(result_root,proof_root)

        self.storeConfig()

    def dump_yaml_data(self,data, yaml_file):
        """Dumps data to a YAML file.

        Args:
          data: The data to be dumped.
          yaml_file: The path to the YAML file.
        """

        with open(yaml_file, 'w') as f:
            yaml.dump(data, f, default_flow_style=False)

    def storeConfig(self,):
        if self.rank == 0:
            # Create a dictionary containing the data to be dumped
            data = {
                "state_dict": self.state_dict,
                "measure_dict": self.measure_dict,
                "data_file_name": self.data_file_name,
                "test_window": self.test_window,
                "forecast_window": self.forecast_window,
                "training_data_fraction": self.td_frac,
                "LSTMhiddensize": self.num_LSTMhiddensize,
                "FFhiddensize": self.num_FFhiddensize,
                "LSTMlayers": self.num_LSTMlayers,
                "num_epoch": self.num_epoch,
                "batch_size": self.batch_size,
                "result_root": self.result_root,
                "proof_root": self.proof_root,
                "lr": self.lr,
                "la_mse": self.la_mse,
                "la_nll_r": self.la_nll_r,
                "la_nll_h": self.la_nll_h,
                "la_CPCT_cov": self.la_CPCT_cov,
                "la_K": self.la_K,
                "lookback_bptt": self.k1,
            }

            if not self.train_mode:
                data["init_time"] = datetime.datetime.fromtimestamp(self.initial_time_stamp).strftime(self.format_string)
                data["start_time"] = datetime.datetime.fromtimestamp(self.start_timestamp).strftime(self.format_string)
                data["duration"] = self.duration
                data["attack_id"] = self.attack_id
                data["attack_start_time"] = datetime.datetime.fromtimestamp(self.attack_timestamp).strftime(self.format_string)

            #dump the data to a YAML file
            self.dump_yaml_data(data, os.path.join(self.result_root,"exp_config.yaml"))

    def plot(self,xticks,T_res_list,UCL_list,alarm_list,SVD_check_list,KCR_check_list,mode="ZKP"):
        sns.set_theme(style="white", context="paper", font_scale=1.5)


        dt = datetime.datetime.fromtimestamp(self.attack_timestamp) #.strftime(self.format_string)
        attack_start = datetime.datetime(1900, 1, 1, dt.hour, dt.minute, dt.second)
        attack_end = attack_start + datetime.timedelta(seconds=self.attack_duration)

        #convert xticks to datetime objects
        try:
            print(xticks)
            xticks_datetime = [datetime.datetime.strptime(tick, "%H:%M:%S") for tick in xticks]
        except ValueError as e:
            print("Error converting xticks to datetime:", e)
            raise

        print(f"xticks range: {xticks_datetime[0]} to {xticks_datetime[-1]}")

        if attack_start < xticks_datetime[0] or attack_end > xticks_datetime[-1]:
            print(attack_start, xticks_datetime)
            print("Attack start or end time is outside the xticks range.")
            attack_start_index = 0  # Default to start of plot
            attack_end_index = len(xticks_datetime) - 1  # Default to end of plot
        else:
            attack_start_index = next((i for i, x in enumerate(xticks_datetime) if x >= attack_start), None)
            attack_end_index = next((i for i, x in enumerate(xticks_datetime) if x >= attack_end), None)

            if attack_start_index is None or attack_end_index is None:
                print("Could not find indices for attack start or end.")
                attack_start_index = 0
                attack_end_index = len(xticks_datetime) - 1

        #plot test statistics and UCL
        plt.figure(figsize=(10, 6))
        plt.rcParams["text.usetex"] = False

        #plot T_res_list and T_res_list_dp
        plt.plot(T_res_list, label=r"$T$", linewidth=2)

        #plot chi_squre_list and chi_squre_list_dp with LaTeX-style labels
        plt.plot(UCL_list, label=r"$\chi^{2}_{\alpha}$", linestyle='--', linewidth=2)

        #attack duration shading
        plt.axvspan(attack_start_index, attack_end_index, color='yellow', alpha=0.3, label='Attack Duration')

        plt.xticks(ticks=list(range(len(xticks))), labels=xticks, fontsize=14, rotation='vertical')

        plt.ylim(0, 100)
        plt.xlim(0, len(xticks))
        #plt.yscale("log")

        #legend
        plt.legend(loc='best', fontsize=14)
        plt.tight_layout()

        filename = os.path.join(self.result_root,f"{self.type}_test_statistic_trends_{mode}.pdf")
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()

        filename = os.path.join(self.result_root,f"{self.type}_test_statistic_trends_{mode}.csv")
        data = zip_longest(xticks_datetime, alarm_list,T_res_list,UCL_list,SVD_check_list,KCR_check_list, fillvalue='')
        with open(filename, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(
                ['timestamp', 'attack_status', 'T_res', 'chi2', "SVD_check","KCR_check"])
            writer.writerows(data)
