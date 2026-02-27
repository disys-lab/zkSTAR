import os, psutil, time, csv, threading, atexit
import matplotlib.pyplot as plt
from flask import Flask, request, jsonify
from datetime import datetime
import json, random, argparse, requests, uuid, ezkl
from requests.exceptions import ConnectionError, Timeout, RequestException

app = Flask(__name__)

cpu_readings = []
mem_readings = []
timestamps = []
metrics_lock = threading.Lock()

def create_timestamped_folder(root):
    # Get the current timestamp in a suitable format
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")

    # Create the folder name with the timestamp
    folder_name = os.path.join(root, f"regulator-system-snapshot-{timestamp}")

    # Create the folder if it doesn't exist
    if not os.path.exists(folder_name):
        os.makedirs(folder_name)

    return folder_name

def log_metrics():
    process = psutil.Process(os.getpid())

    while True:
        now = time.time()
        cpu = psutil.cpu_percent(interval=0.1)
        rss = process.memory_info().rss
        with metrics_lock:
            timestamps.append(datetime.fromtimestamp(now))
            cpu_readings.append(cpu)
            mem_readings.append(rss)
        time.sleep(1)


def summarize_metrics(metrics_filename="regulator_system_metrics.csv",plot_filename="regulator_system_plot.png",output_dir="."):

    result_root = create_timestamped_folder(output_dir)
    metrics_path = os.path.join(result_root, metrics_filename)
    plot_path = os.path.join(result_root, plot_filename)

    if not timestamps:
        print("No metrics collected. Skipping summary.")
        return
    with metrics_lock:
        with open(metrics_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp", "cpu_percent", "rss_bytes"])
            for t, cpu, rss in zip(timestamps, cpu_readings, mem_readings):
                writer.writerow([t, cpu, rss])

        avg_cpu = sum(cpu_readings) / len(cpu_readings) if cpu_readings else 0
        avg_mem = sum(mem_readings) / len(mem_readings) if mem_readings else 0

        print(f"Average CPU usage: {avg_cpu:.2f}%")
        print(f"Average Memory usage: {avg_mem/ (1024 ** 2):.2f} MB")

        plt.figure(figsize=(10, 4))
        plt.plot(timestamps, cpu_readings, label="CPU (%)")
        plt.plot(timestamps, [rss / (1024 ** 2) for rss in mem_readings], label="Memory (MB)")
        plt.xlabel("Time")
        plt.ylabel("Usage")
        plt.title("Regulator Resource Utilization")
        plt.legend()
        plt.xticks(rotation=45, fontsize=8)
        plt.tight_layout()
        plt.savefig(plot_path)
        print(f"Plot saved to: {plot_path}")

        cpu_readings.clear()
        mem_readings.clear()
        timestamps.clear()

def start_proof_job(utility_url, dataset, config_combination, proof_type, time_instance):
    url = f"{utility_url}/proof-jobs"
    job_id = uuid.uuid4().hex
    payload = {
        "dataset": dataset,
        "config_combination": config_combination,
        "proof_type": proof_type,
        "time_instance": time_instance,
        "job_id": job_id
    }
    print(f"Requested job_id={job_id}")

    try:
        r = requests.post(url, json=payload, timeout=10)
        r.raise_for_status()  # raises HTTPError for bad status codes

        return job_id

    except Timeout:
        print(f"Warning: request to start proof job timed out. We will now try to keep polling for {job_id}")
        return job_id

    except ConnectionError:
        print(f"Warning: could not connect to utility service. We will now try to keep polling for {job_id}")
        return job_id

    except RequestException as e:
        print(f"Warning: request failed with error: {e}. Ignoring and continuing...")
        return None

def get_status(utility_url, job_id):
    url = f"{utility_url}/proof-jobs/{job_id}"
    try:
        r = requests.get(url, timeout=10)
        if r.status_code != 200:
            raise RuntimeError(f"Status fetch failed: {r.status_code} {r.text}")
        return {"error": False,"timeout":False,"response":r.json()}

    except Timeout:
        return {"error": False, "timeout":True, "response": "The request timed out (server took too long to respond). Trying again..."}

    except ConnectionError:
        return {"error": True,"timeout":False,"response": "Error: Failed to connect to the server (check host/port/network)."}

    except RequestException as e:
        return {"error":True,"timeout":False, "response":f"Error: An unexpected error occurred -> {e}"}

def wait_for_job(utility_url,job_id,poll_min_s=1.5,poll_max_s=3.0,):
    max_wait_s=1200

    """poll until job is done ot an error"""
    start = time.time()
    while True:
        job_response = get_status(utility_url, job_id)
        timeout = job_response.get("timeout",False)
        error = job_response.get("error",True)
        if timeout and not error:
            print(job_response.get("response","Timeout occured while trying to get status"))
        elif error:
            print(job_response.get("response","Timeout occured while trying to get status"))
            print("Regulator Exiting...")
            break
        else:
            job = job_response.get("response")
            status = job.get("status")
            print(f"Job {job_id} status: {status}")
            if status in ("done", "error"):
                return job
            # timeout?
            if (time.time() - start) > max_wait_s:
                raise TimeoutError(f"Job {job_id} did not finish within {max_wait_s} seconds")
            time.sleep(random.uniform(poll_min_s, poll_max_s))

def download_vk(utility_url,dataset,config_combination,proof_type,out_path,):
    """fetchVK and save to disk. returns True if saved."""
    url = f"{utility_url}/fetch-vk"
    payload = {
        "dataset": dataset,
        "config_combination": config_combination,
        "proof_type": proof_type,
    }
    r = requests.post(url, json=payload, stream=True, timeout=60)
    if r.status_code != 200:
        # Server returns JSON error body on 404/other
        try:
            print(f"VK fetch failed: {r.status_code} {r.json()}")
        except Exception:
            print(f"VK fetch failed: {r.status_code} {r.text}")
        return False

    # If server set a filename, great; otherwise use provided out_path (Flask send_file sets Content-Disposition; we can honor it if present)
    cd = r.headers.get("Content-Disposition", "")
    if "filename=" in cd:
        fname = cd.split("filename=", 1)[1].strip().strip('"')
        if os.path.isdir(out_path):
            out_path = os.path.join(out_path, fname)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        for chunk in r.iter_content(chunk_size=1 << 14):
            if chunk:
                f.write(chunk)
    print(f"VK saved to {out_path}")
    return True

def download_cc(utility_url,dataset,config_combination,proof_type,out_path,):
    """fetch compiled_circuit and save to disk. returns True if saved."""
    url = f"{utility_url}/fetch-cc"
    payload = {
        "dataset": dataset,
        "config_combination": config_combination,
        "proof_type": proof_type,
    }
    r = requests.post(url, json=payload, stream=True, timeout=60)
    if r.status_code != 200:
        # Server returns JSON error body on 404/other
        try:
            print(f"CC fetch failed: {r.status_code} {r.json()}")
        except Exception:
            print(f"CC fetch failed: {r.status_code} {r.text}")
        return False

    # If server set a filename, great; otherwise use provided out_path (Flask send_file sets Content-Disposition; we can honor it if present)
    cd = r.headers.get("Content-Disposition", "")
    if "filename=" in cd:
        fname = cd.split("filename=", 1)[1].strip().strip('"')
        if os.path.isdir(out_path):
            out_path = os.path.join(out_path, fname)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        for chunk in r.iter_content(chunk_size=1 << 14):
            if chunk:
                f.write(chunk)
    print(f"CC saved to {out_path}")
    return True

def download_settings(utility_url,dataset,config_combination,proof_type,out_path,):
    """fetch compiled_circuit and save to disk. returns True if saved."""
    url = f"{utility_url}/fetch-settings"
    payload = {
        "dataset": dataset,
        "config_combination": config_combination,
        "proof_type": proof_type,
    }
    r = requests.post(url, json=payload, stream=True, timeout=60)
    if r.status_code != 200:
        # Server returns JSON error body on 404/other
        try:
            print(f"Settings fetch failed: {r.status_code} {r.json()}")
        except Exception:
            print(f"Settings fetch failed: {r.status_code} {r.text}")
        return False

    # If server set a filename, great; otherwise use provided out_path (Flask send_file sets Content-Disposition; we can honor it if present)
    cd = r.headers.get("Content-Disposition", "")
    if "filename=" in cd:
        fname = cd.split("filename=", 1)[1].strip().strip('"')
        if os.path.isdir(out_path):
            out_path = os.path.join(out_path, fname)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        for chunk in r.iter_content(chunk_size=1 << 14):
            if chunk:
                f.write(chunk)
    print(f"Settings saved to {out_path}")
    return True

def create_utility_snapshot(utility_url):
    url = f"{utility_url}/create-utility-snapshot"
    payload = {
        "container_name": "utility-prover",
    }
    r = requests.post(url,json=payload)
    if r.status_code != 200:
        # Server returns JSON error body on 404/other
        try:
            print(f"Utility snapshot failed: {r.status_code} {r.json()}")
        except Exception:
            print(f"Utility snapshot failed: {r.status_code} {r.text}")
        return False
    else:
        print("Utility snapshot successfully created.")
        return True

def examine_prediction_io(utility_url,dataset, config_combination, proof_type, time_instance):
    print(f"Examining prediction witness for time_instance={time_instance}")
    url = f"{utility_url}/prediction-io"
    payload = {
        "dataset": dataset,
        "config_combination": config_combination,
        "proof_type": proof_type,
        "time_instance": time_instance,
    }

    try:
        r = requests.post(url, json=payload, timeout=10)
        r.raise_for_status()  # raises HTTPError for bad status codes

    except Timeout:
        print(f"Warning: request to start proof job timed out")
        return False

    except ConnectionError:
        print(f"Warning: could not connect to utility service.")
        return False

    except RequestException as e:
        print(f"Warning: request failed with error: {e}. Ignoring and continuing...")
        return False

    if r.status_code != 202:
        # Server returns JSON error body on 404/other
        try:
            print(f"Prediction witness hash fetch failed: {r.status_code} {r.json()}")
        except Exception:
            print(f"Prediction witness hash fetch failed: {r.status_code} {r.text}")
        return False
    else:
        print("Prediction witness hash fetch succeeded")
        reply = r.json()

        prediction_output = reply.get("response",False)
        if prediction_output:
            print(f"INPUT:  hash(current_h):                        {prediction_output['processed_inputs']['poseidon_hash'][0]}")
            print(f"INPUT:  hash(current_P):                        {prediction_output['processed_inputs']['poseidon_hash'][1]}")
            print(f"INPUT:  hash(current_residual):                 {prediction_output['processed_inputs']['poseidon_hash'][2]}")
            print(f"INPUT:  hash(current_residual_covariance):      {prediction_output['processed_inputs']['poseidon_hash'][3]}")
            print(f"INPUT:  hash(current_y):                        {prediction_output['processed_inputs']['poseidon_hash'][4]}")
            print(f"INPUT:  hash(current_jac_fh):                   {prediction_output['processed_inputs']['poseidon_hash'][5]}")
            print(f"INPUT:  hash(current_jac_Ch):                   {prediction_output['processed_inputs']['poseidon_hash'][6]}")
            print(f"INPUT:  hash(current_Kt):                       {prediction_output['processed_inputs']['poseidon_hash'][7]}")
            print(f"INPUT:  hash(current_KCR_status):               {prediction_output['processed_inputs']['poseidon_hash'][8]}")
            print(f"OUTPUT: hash(predicted_h):                      {prediction_output['processed_outputs']['poseidon_hash'][0]}")
            print(f"OUTPUT: hash(predicted_P):                      {prediction_output['processed_outputs']['poseidon_hash'][1]}")
            print(f"OUTPUT: hash(predicted_residual):               {prediction_output['processed_outputs']['poseidon_hash'][2]}")
            print(f"OUTPUT: hash(predicted_residual_covariance):    {prediction_output['processed_outputs']['poseidon_hash'][3]}")
            print(f"OUTPUT: hash(predicted_KCR_status):             {prediction_output['processed_outputs']['poseidon_hash'][4]}")
            return True
        else:
            print(f"PredictionOutput:Couldnt parse JSON reply:{reply}")
            return False


def examine_hypothesis_io(utility_url,dataset, config_combination, proof_type, time_instance):
    print(f"Examining hypothesis witness for time_instance={time_instance}")
    url = f"{utility_url}/hypothesis-io"
    payload = {
        "dataset": dataset,
        "config_combination": config_combination,
        "proof_type": proof_type,
        "time_instance": time_instance,
    }

    try:
        r = requests.post(url, json=payload, timeout=10)
        r.raise_for_status()  # raises HTTPError for bad status codes

    except Timeout:
        print(f"Warning: request to start proof job timed out")
        return False

    except ConnectionError:
        print(f"Warning: could not connect to utility service.")
        return False

    except RequestException as e:
        print(f"Warning: request failed with error: {e}. Ignoring and continuing...")
        return False

    if r.status_code != 202:
        # Server returns JSON error body on 404/other
        try:
            print(f"Prediction witness hash fetch failed: {r.status_code} {r.json()}")
        except Exception:
            print(f"Prediction witness hash fetch failed: {r.status_code} {r.text}")
        return False
    else:
        print("Prediction witness hash fetch succeeded")
        reply = r.json()
        hypothesis_output = reply.get("response", False)
        if hypothesis_output:
            print(f"INPUT:  hash(predicted_residual):             {hypothesis_output['processed_inputs']['poseidon_hash'][0]}")
            print(f"INPUT:  hash(predicted_residual_covariance):  {hypothesis_output['processed_inputs']['poseidon_hash'][1]}")
            print(f"INPUT:  hash(predicted_U):                    {hypothesis_output['processed_inputs']['poseidon_hash'][2]}")
            print(f"INPUT:  hash(predicted_S):                    {hypothesis_output['processed_inputs']['poseidon_hash'][3]}")
            print(f"INPUT:  hash(kcr_status_check):               {hypothesis_output['processed_inputs']['poseidon_hash'][4]}")

            alarm_status_output = hypothesis_output['processed_outputs']["rescaled_outputs"][0]
            SVD_check_output = hypothesis_output['processed_outputs']["rescaled_outputs"][1]
            KCR_check_output = hypothesis_output['processed_outputs']["rescaled_outputs"][2]
            chi_square_test_statistic_output = hypothesis_output['processed_outputs']["rescaled_outputs"][3]
            # svd_diff_output = hypothesis_output['pretty_elements']["rescaled_outputs"][4]
            # svd_threshold_output = hypothesis_output['pretty_elements']["rescaled_outputs"][5]
            #print(f"KCR_pred_status:{KCR_status}")

            print(f"alarm_status:{alarm_status_output}")
            print(f"SVD_check_pass:{SVD_check_output}")
            print(f"KCR_hyp_status:{KCR_check_output}")
            print(f"CS_Test_Stat:{chi_square_test_statistic_output}")

            return True
        else:
            print(f"HypothesisOutput: Couldnt parse JSON reply:{reply}")
            return False

def str2bool(v):
    return str(v).lower() in ("yes", "true", "t", "1", "Yes", "YES", "Y", "True")

def main():
    ap = argparse.ArgumentParser(description="Regulator client for Utility proofs")
    ap.add_argument("--utility", default="http://localhost:5002", help=f"Server base URL (default: http://localhost:5002)")
    ap.add_argument("--utility-stats-logger", default="http://localhost:5003", help=f"Stats logger base URL (default: http://localhost:5003)")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--exam-hash", dest="exam_hash", type=str2bool, default=False, help="print nonced Poseidon hashes of circuit inputs/outputs for the given time instance instead of running the full prover")
    ap.add_argument("--config", required=True, help="config_combination (e.g., scale_DVAL16/scale12)")
    ap.add_argument("--ptype", required=True, help="proof_type (e.g., prediction or hypothesis)")
    ap.add_argument("--tinst", required=True, help="comma-separated list of time_instance indices to process (e.g., 0,1,2,3)")
    ap.add_argument("--result-dir", default="./results/", help="path or directory to save the VK")
    ap.add_argument("--vk-out", default="test.vk", help="VK file name")
    ap.add_argument("--settings-out", default="settings.json", help="settings file name")
    #ap.add_argument("--pf-out", default="test.pf", help="Path or directory to save the proof")
    #ap.add_argument("--cc-out", default="network.compiled", help="CC file name")
    ap.add_argument("--verify-proof", type=str2bool, default=True, help="skip proof verification if set to False")
    args = ap.parse_args()

    sanitized_config = args.config.replace("/",".")
    os.makedirs(args.result_dir,exist_ok=True)
    time_instances = [t.strip() for t in args.tinst.split(',')]

    if not args.exam_hash and len(time_instances) > 1:
        ap.error("proof generation is resource-intensive and cannot be run for multiple time instances at once. "
                 "Specify a single --tinst value for proof generation, or pass --exam-hash yes to inspect hashes across multiple time instances.")

    print(f"Utility URL={args.utility}")
    for time_instance in time_instances:
        print(f"Processing time_instance={time_instance}")
        if args.exam_hash:
            if args.ptype == "prediction":
                _ = examine_prediction_io( utility_url=args.utility,
                                            dataset=args.dataset,
                                            config_combination=args.config,
                                            proof_type=args.ptype,
                                            time_instance=time_instance,)

            elif args.ptype == "hypothesis":
                _ = examine_hypothesis_io(utility_url=args.utility,
                                               dataset=args.dataset,
                                               config_combination=args.config,
                                               proof_type=args.ptype,
                                               time_instance=time_instance, )
        else:
            #start proof job
            job_id = start_proof_job(
                utility_url=args.utility,
                dataset=args.dataset,
                config_combination=args.config,
                proof_type=args.ptype,
                time_instance=time_instance,
            )

            if job_id is not None:

                #keep polling till job is over
                job = wait_for_job(args.utility, job_id)

                #gt result
                print("final job status:\n", json.dumps(job, indent=2))

                proof = job["result"].get("proof", False) if job.get("result", False) else False

                if proof:
                    proof_path = os.path.join(args.result_dir,f"proof.{args.dataset}.{sanitized_config}.{args.ptype}.{time_instance}")
                    mod_vk_path = os.path.join(args.result_dir,f"{args.vk_out}.{args.dataset}.{sanitized_config}.{args.ptype}")
                    #mod_cc_path = os.path.join(args.result_dir,f"{args.cc_out}.{args.dataset}.{sanitized_config}.{args.ptype}")
                    mod_settings_path = os.path.join(args.result_dir,f"{args.settings_out}.{args.dataset}.{sanitized_config}.{args.ptype}")

                    with open(proof_path, "w") as file:
                        json.dump(job["result"]["proof"], file)

                    print("Requesting utility to create a snapshot")
                    _ = create_utility_snapshot(utility_url=args.utility_stats_logger)

                    #just check if vk present
                    if args.verify_proof:
                        if not os.path.isfile(mod_vk_path):
                            _ = download_vk(
                                utility_url=args.utility,
                                dataset=args.dataset,
                                config_combination=args.config,
                                proof_type=args.ptype,
                                out_path=mod_vk_path,
                            )

                        if not os.path.isfile(mod_settings_path):
                            _ = download_settings(
                                utility_url=args.utility,
                                dataset=args.dataset,
                                config_combination=args.config,
                                proof_type=args.ptype,
                                out_path=mod_settings_path,
                            )

                        try:
                            ok = ezkl.verify(proof_path=proof_path,settings_path=mod_settings_path,vk_path=mod_vk_path,)
                            if ok:
                                print(f"EZKL VERIFICATION PASSED:\n\tproof_path={proof_path}\n\tsettings_path={mod_settings_path}\n\tvk_path={mod_vk_path}")
                            else:
                                print(f"EZKL VERIFICATION FAILED:\n\tproof_path={proof_path}\n\tsettings_path={mod_settings_path}\n\tvk_path={mod_vk_path}")
                        except Exception as e:
                            print(f"Exception {e}:\n\tproof_path={proof_path}\n\tsettings_path={mod_settings_path}\n\tvk_path={mod_vk_path}")

                else:
                    print(f"Proof recieved from utility not formatted correctly")

if __name__ == '__main__':
    threading.Thread(target=log_metrics, daemon=True).start()
    atexit.register(summarize_metrics)
    main()
