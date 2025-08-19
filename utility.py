import matplotlib.pyplot as plt
from flask import Flask, request, jsonify, url_for, abort, send_file
import psutil, time, csv, threading, os, atexit, requests
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
import ezkl

app = Flask(__name__)

cpu_readings = []
mem_readings = []
timestamps = []
metrics_lock = threading.Lock()

PROOF_ROOT= os.path.join("/utility","results","proofs")

#lightweight in-memory job store
JOBS = {}  # job_id -> {"status": "queued|running|done|error", "result": dict|None, "error": str|None}

#thread pool for putting proving jobs on the backburner. Going with 5 threads since we are not building this for extreme scale.
EXECUTOR = ThreadPoolExecutor(max_workers=5)

def create_timestamped_folder(root):
    # Get the current timestamp in a suitable format
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")

    # Create the folder name with the timestamp
    folder_name = os.path.join(root, f"utility-system-snapshot-{timestamp}")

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

def summarize_metrics(metrics_filename="utility_system_metrics.csv",plot_filename="utility_system_plot.png",output_dir="."):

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

def generate_proof(proof_gen_details):
    try:
        #witness_path,compiled_model_path,pk_path,proof_path
        witness_path = proof_gen_details.get("witness_path",None)
        compiled_model_path = proof_gen_details.get("compiled_model_path",None)
        pk_path = proof_gen_details.get("pk_path",None)
        proof_path = proof_gen_details.get("proof_path",None)

        if not witness_path or not compiled_model_path or not pk_path or not proof_path:
            return {"error": True, "path_error": f"witness_path:{witness_path} compiled_model_path:{compiled_model_path} pk_path:{pk_path} proof_path:{proof_path}"}

        else:

                proof = ezkl.prove(witness_path, compiled_model_path, pk_path, proof_path, "single",)
                return {"error": False, "proof": proof}
    except Exception as e:
        return {"error": True, "proving_error": f"Exception {e}"}


def _run_job(job_id, proof_gen_details):
    try:
        JOBS[job_id]["status"] = "running"
        result = generate_proof(proof_gen_details)
        JOBS[job_id].update({"status": "done", "result": result})
    except Exception as e:
        JOBS[job_id].update({"status": "error", "error": str(e)})

@atexit.register
def _shutdown_executor():
    EXECUTOR.shutdown(wait=False)


@app.post("/proof-jobs")
def start_proof_job():
    try:
        data = request.get_json()

        dataset = data["dataset"]
        config_combination = data["config_combination"]
        proof_type = data["proof_type"]
        time_instance = data["time_instance"]
        job_id = data["job_id"]


        witness_path = os.path.join(PROOF_ROOT,dataset,config_combination,"proof",proof_type,f"witness_{time_instance}.json")
        compiled_model_path = os.path.join(PROOF_ROOT,dataset,config_combination,"proof",proof_type,f"network.compiled")
        pk_path = os.path.join(PROOF_ROOT, dataset, config_combination, "proof", proof_type, f"test.pk")
        proof_path = os.path.join(PROOF_ROOT, dataset, config_combination, "proof", proof_type,f"proof_{time_instance}.pf")

        witness_exists = os.path.isfile(witness_path)
        compiled_model_path_exists = os.path.isfile(compiled_model_path)
        pk_path_exists = os.path.isfile(pk_path)

        if not witness_exists or not compiled_model_path_exists or not pk_path_exists:
            return jsonify({"error": True, "path_exists_error": f"witness_exists:{witness_exists} compiled_model_exists:{compiled_model_path_exists} pk_exists:{pk_path_exists}"}), 404

        os.makedirs(os.path.dirname(proof_path), exist_ok=True)

        payload ={
            "witness_path":witness_path,
            "compiled_model_path":compiled_model_path,
            "pk_path":pk_path,
            "proof_path":proof_path
        }

        #job_id = uuid.uuid4().hex
        JOBS[job_id] = {"status": "queued", "result": None, "error": None}
        EXECUTOR.submit(_run_job, job_id, payload)

        # 202 Accepted with Location to check status
        return jsonify({"job_id": job_id, "status_url": f"proof-jobs/{job_id}"}),202
            #{"Location": url_for("get_status", job_id=job_id, _external=True)},
    except Exception as e:
        return jsonify({"error": True, "exception":str(e)}), 404


@app.get("/proof-jobs/<job_id>")
def get_status(job_id):
    """Poll job status (and result if done)."""
    job = JOBS.get(job_id)
    if not job:
        abort(404, description="Unknown job id")
    # you can choose to hide result until 'done'
    return jsonify(job)


@app.delete("/proof-jobs/<job_id>")
def cancel_job(job_id):
    """Optional: mark a job as cancelled (this demo doesn't preempt threads)."""
    job = JOBS.get(job_id)
    if not job:
        abort(404, description="Unknown job id")
    if job["status"] in ("done", "error"):
        return jsonify({"ok": False, "msg": "Already finished"}), 409
    job["status"] = "error"
    job["error"] = "cancelled"
    return jsonify({"ok": True})


def get_vk(dataset,config_combination,proof_type,):
    vk_path = os.path.join(PROOF_ROOT,dataset,config_combination,"proof",proof_type,"test.vk")
    if not vk_path or not os.path.isfile(vk_path):
        return None #jsonify({"error": True, "vk": None, "detail": "No VK available"}), 404
    else:
        return vk_path

@app.route('/fetchVK', methods=["POST"])
def fetch_vk():
    try:
        data = request.get_json()
        dataset = data["dataset"]
        config_combination=data["config_combination"]
        proof_type=data["proof_type"]

        vk_path = get_vk(dataset,config_combination,proof_type)

        if not vk_path:
            return jsonify({"error": True, "vk": None, "detail": "No VK available"}), 404

        else:
            filename = os.path.basename(vk_path)
            return send_file(
                vk_path,
                mimetype="application/octet-stream",
                as_attachment=True,
                download_name=filename,
                conditional=True
            )

    except Exception as e:
        return jsonify({"error": True, "exception":str(e)}), 404

@app.route('/createUtilitySnapshot', methods=['POST'])
def create_regulator_snapshot():
    try:
        summarize_metrics(output_dir="/utility/results/")
        return jsonify({"status": "success", "message": "System metrics snapshot created."}), 200
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

if __name__ == '__main__':
    UTILITY_PORT = os.getenv("UTILITY_PORT", 5002)
    threading.Thread(target=log_metrics, daemon=True).start()
    atexit.register(summarize_metrics)
    app.run(host='0.0.0.0', port=UTILITY_PORT)



# @app.route('/proveTemporalConsistency', methods=['POST'])
# def prove_temporal_consistency():
#     try:
#         data = request.get_json()
#
#         config_combination = data["config_combination"]
#         time_instance_no = data["time_instance_no"]
#         #regulator_host = data["regulator_host"] #must include hostname:port (if any)
#         witness_path =
#         #res = ezkl.prove(witness_path, compiled_model_path, pk_path, proof_path, "single",)
#
#         return jsonify(attack_status_dict)
#
#     except Exception as e:
#         return jsonify({"error": str(e)}), 400
#
#
# @app.route('/proveStatisticalCompliance', methods=['POST'])
# def prove_statistical_compliance():
#     pass


# @app.route('/generateWitness', methods=['POST'])
# def generate_witnesses():
#     config_file_name = os.environ["CONFIG_FILE"]
#     tr = Trainer(config_file_name=config_file_name, )
#
#     model_id = os.environ["LOAD_MODEL"]
#     tr.buildModel(model_id)
#
#     tr.forecastHorizon()
#
# @app.route('/createUtilitySnapshot', methods=['POST'])
# def create_regulator_snapshot():
#     try:
#         summarize_metrics(output_dir="/utility/results/")
#         return jsonify({"status": "success", "message": "System metrics snapshot created."}), 200
#     except Exception as e:
#         return jsonify({"status": "error", "message": str(e)}), 500