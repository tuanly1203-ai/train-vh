"""vLLM server wrapper for high-throughput inference."""

import subprocess
import sys
from typing import Optional


def start_vllm_server(
    model_path: str,
    host: str = "0.0.0.0",
    port: int = 8000,
    gpu_utilization: float = 0.85,
    max_model_len: int = 4096,
    dtype: str = "bfloat16",
) -> subprocess.Popen:
    """
    Start a vLLM OpenAI-compatible API server.

    The server exposes endpoints compatible with OpenAI API format:
    - POST /v1/completions
    - POST /v1/chat/completions
    """
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", model_path,
        "--host", host,
        "--port", str(port),
        "--dtype", dtype,
        "--gpu-memory-utilization", str(gpu_utilization),
        "--max-model-len", str(max_model_len),
    ]

    print(f"Starting vLLM server on {host}:{port}")
    print(f"  Model: {model_path}")
    print(f"  Command: {' '.join(cmd)}")

    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return process


def main():
    """CLI entry point for starting the vLLM server."""
    import argparse

    parser = argparse.ArgumentParser(description="Start vLLM inference server")
    parser.add_argument("--model", required=True, help="Path to model checkpoint")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--gpu-utilization", type=float, default=0.85)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--dtype", default="bfloat16")
    args = parser.parse_args()

    process = start_vllm_server(
        model_path=args.model,
        host=args.host,
        port=args.port,
        gpu_utilization=args.gpu_utilization,
        max_model_len=args.max_model_len,
        dtype=args.dtype,
    )

    try:
        for line in process.stdout:
            print(line, end="")
    except KeyboardInterrupt:
        print("\nShutting down vLLM server...")
        process.terminate()
        process.wait()


if __name__ == "__main__":
    main()
