"""Start all 9 microservices locally (no Docker), each as its own uvicorn process.

    python run_local.py            # start everything, Ctrl+C to stop
    python run_local.py --seed     # ...and load demo data once the services are up
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import urllib.request

from common.config import SERVICE_PORTS

ROOT = os.path.dirname(os.path.abspath(__file__))
# Start downstream services first, gateway last.
ORDER = ["notification", "customer", "billing", "policy", "claims", "auth", "knowledge", "assistant", "gateway"]


def load_dotenv(path: str) -> dict[str, str]:
    """Read KEY=value lines from .env (no extra dependency). Real environment variables win."""
    values: dict[str, str] = {}
    if not os.path.exists(path):
        return values
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            value = value.strip().strip('"').strip("'")
            if value:  # empty entries in .env must not blank out anything
                values[key.strip()] = value
    return values


def wait_healthy(port: int, timeout: float = 30) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as r:
                if r.status == 200:
                    return True
        except OSError:
            time.sleep(0.3)
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", action="store_true", help="load demo data after startup")
    ap.add_argument("--reload", action="store_true", help="auto-reload on code changes")
    args = ap.parse_args()

    procs: list[subprocess.Popen] = []
    env = {**load_dotenv(os.path.join(ROOT, ".env")), **os.environ, "PYTHONPATH": ROOT}
    provider = (env.get("ASSISTANT_PROVIDER") or env.get("ASSISTANT_MODEL_MODE") or "auto").lower()
    azure_chat = all(env.get(k) for k in ("AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_CHAT_DEPLOYMENT"))
    if provider == "auto":
        provider = ("anthropic" if env.get("ANTHROPIC_API_KEY") else "azure" if azure_chat
                    else "groq" if env.get("GROQ_API_KEY") else "local")
    if provider == "azure":
        print(f"AI assistant: Azure OpenAI (deployment {env.get('AZURE_OPENAI_CHAT_DEPLOYMENT') or 'NOT SET'})")
    elif provider == "groq":
        print(f"AI assistant: Groq ({env.get('GROQ_MODEL', 'openai/gpt-oss-120b')})")
    elif provider == "anthropic":
        print(f"AI assistant: Claude ({env.get('ASSISTANT_MODEL', 'claude-opus-5-5')})")
    else:
        print("AI assistant: offline model (no API key in environment or .env)")
    print(f"Knowledge: embeddings={env.get('EMBEDDING_PROVIDER') or 'fastembed'}, "
          f"vector store={env.get('VECTOR_STORE') or 'qdrant'}, documents={env.get('BLOB_STORE') or 'local'}")
    for name in ORDER:
        port = SERVICE_PORTS[name]
        cmd = [sys.executable, "-m", "uvicorn", f"services.{name}.main:app", "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"]
        if args.reload:
            cmd.append("--reload")
        procs.append(subprocess.Popen(cmd, cwd=ROOT, env=env))
        ok = wait_healthy(port)
        print(f"  {'up  ' if ok else 'FAIL'} {name:<13} http://127.0.0.1:{port}")
        if not ok:
            for p in procs:
                p.terminate()
            return 1

    print("\nInsureCo is running:")
    print("  Web app  -> http://127.0.0.1:8000  (customer portal + staff console)")
    print("  Staff    -> admin@insure.local / admin12345")
    if args.seed:
        subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "seed_demo.py")], cwd=ROOT, env=env)
    print("\nPress Ctrl+C to stop.")
    try:
        while all(p.poll() is None for p in procs):
            time.sleep(1)
        print("A service exited unexpectedly; shutting down.")
    except KeyboardInterrupt:
        pass
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
        for p in procs:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
    return 0


if __name__ == "__main__":
    sys.exit(main())
