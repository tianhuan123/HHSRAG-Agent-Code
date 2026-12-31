from pathlib import Path
import subprocess
import sys
import time
import os

ROOT = Path(__file__).resolve().parent

BACKEND_PORT = "8310"
FRONTEND_PORT = "8601"

backend_cmd = [
    sys.executable,
    "-m",
    "uvicorn",
    "backend.application_main:app",
    "--host",
    "127.0.0.1",
    "--port",
    BACKEND_PORT,
]

frontend_cmd = [
    sys.executable,
    "-m",
    "streamlit",
    "run",
    str(ROOT / "frontend" / "app.py"),
    "--server.address",
    "127.0.0.1",
    "--server.port",
    FRONTEND_PORT,
    "--browser.gatherUsageStats",
    "false",
]

# 关键：让前端请求新的后端端口
frontend_env = os.environ.copy()
frontend_env["HHS_QA_API_BASE"] = f"http://127.0.0.1:{BACKEND_PORT}"

backend_process = None
frontend_process = None

try:
    print(f"[Launcher] Starting backend on http://127.0.0.1:{BACKEND_PORT}")
    backend_process = subprocess.Popen(backend_cmd, cwd=ROOT)

    time.sleep(3)

    print(f"[Launcher] Starting frontend on http://127.0.0.1:{FRONTEND_PORT}")
    frontend_process = subprocess.Popen(frontend_cmd, cwd=ROOT, env=frontend_env)

    print(f"[Launcher] Frontend URL: http://127.0.0.1:{FRONTEND_PORT}")

    backend_process.wait()
    frontend_process.wait()

except KeyboardInterrupt:
    print("\n[Launcher] Shutting down...")

finally:
    if frontend_process and frontend_process.poll() is None:
        frontend_process.terminate()

    if backend_process and backend_process.poll() is None:
        backend_process.terminate()
