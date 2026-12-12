"""Two original readers on the explicitly authorized remote GPU3, finite lease."""
import datetime
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import time

UUID = "GPU-fa5f23c6-7762-34a6-dda7-c8d2ac7ccba3"
ROOT = Path("/home/cks/csemem-resume-20261205")
ENV = "/home/cks/mem_llm/native-memory-routing/.judge-env312"
MODEL = "/home/cks/csemem-reader-coder390-20261117/model"
DEADLINE = datetime.datetime(2026, 12, 5, 7, 57).timestamp()
CHILDREN = []


def stop():
    for proc in CHILDREN:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    for proc in CHILDREN:
        try:
            proc.wait(timeout=35)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def main():
    ROOT.mkdir(exist_ok=True)
    row = subprocess.check_output(["nvidia-smi", "-i", "3", "--query-gpu=uuid,memory.used,memory.free", "--format=csv,noheader,nounits"], text=True).strip().split(", ")
    if row[0] != UUID or int(row[1]) >= 1024 or int(row[2]) < 93000 or time.time() >= DEADLINE:
        raise RuntimeError("remote GPU3 unavailable or lease expired")
    for port in (18876, 18877, 18892):
        import socket
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                raise RuntimeError("owned lease port is already live")
    if __import__("shutil").disk_usage("/").free < 50 * 1024**3:
        raise RuntimeError("remote root free space below 50 GiB")
    total = int(subprocess.check_output([ENV + "/bin/python", "-I", "-c", "import torch;print(torch.cuda.get_device_properties(3).total_memory)"], text=True).strip())
    fraction = 41.8 * 1024**3 / total
    env = {k: v for k, v in os.environ.items() if k.lower() not in {"http_proxy", "https_proxy", "all_proxy"}}
    env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="3", OMP_NUM_THREADS="4",
               VLLM_WORKER_MULTIPROC_METHOD="spawn", VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS="1",
               PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    for port in (18876, 18877):
        args = [ENV + "/bin/python", "-I", "-B", "-u", "-m", "vllm.entrypoints.openai.api_server",
                "--model", MODEL, "--served-model-name", "csemem-coder390-FP8-20261104-v1",
                "--host", "127.0.0.1", "--port", str(port), "--tensor-parallel-size", "1",
                "--distributed-executor-backend", "mp", "--dtype", "bfloat16", "--quantization", "fp8",
                "--max-model-len", "131072", "--max-num-seqs", "128", "--max-num-batched-tokens", "4096",
                "--gpu-memory-utilization", str(fraction), "--enable-prefix-caching", "--language-model-only",
                "--generation-config", "vllm", "--default-chat-template-kwargs", '{"enable_thinking":false}',
                "--logprobs-mode", "processed_logprobs", "--compilation-config",
                '{"cudagraph_capture_sizes":[1,2,4,8,12,16,24,32,48,64]}']
        env["VLLM_PORT"] = str(port + 20000)
        log = (ROOT / f"reader-{port}.log").open("ab", buffering=0)
        proc = subprocess.Popen(["/usr/bin/nice", "-n", "5", *args], env=env,
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        CHILDREN.append(proc)
        print(json.dumps({"event": "reader_started", "port": port, "pid": proc.pid, "gpu_uuid": UUID,
                          "memory_GiB": 41.8, "hard_deadline": DEADLINE}), flush=True)
        if port == 18876:
            import urllib.request
            end = min(DEADLINE, time.time() + 1200)
            while time.time() < end:
                if proc.poll() is not None:
                    stop()
                    raise RuntimeError("first remote reader failed before second admission")
                ready, _, _ = select.select([sys.stdin.buffer], [], [], 3)
                if ready and not sys.stdin.buffer.readline():
                    stop()
                    raise RuntimeError("lease connection closed during startup")
                try:
                    with urllib.request.urlopen("http://127.0.0.1:18876/v1/models", timeout=2) as response:
                        if response.status == 200:
                            break
                except Exception:
                    pass
            else:
                stop()
                raise RuntimeError("first remote reader never became healthy")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    signal.signal(signal.SIGHUP, lambda *_: sys.exit(129))
    try:
        while time.time() < DEADLINE:
            ready, _, _ = select.select([sys.stdin.buffer], [], [], 20)
            if not ready or not sys.stdin.buffer.readline():
                print("SSH heartbeat lost; stop only this lease", flush=True)
                break
            if any(p.poll() is not None for p in CHILDREN):
                raise RuntimeError("reader exited; stop only owned sibling and report")
    finally:
        stop()
        row = subprocess.check_output(["nvidia-smi", "-i", "3", "--query-gpu=uuid,memory.used", "--format=csv,noheader"], text=True)
        (ROOT / "lease-release.txt").write_text(row)
        print("REMOTE_LEASE_RELEASED " + row.strip(), flush=True)


if __name__ == "__main__":
    main()
