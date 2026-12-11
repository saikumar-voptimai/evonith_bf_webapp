"""Start the Svelte dev server, the twin-api, the twin-worker and Streamlit (/legacy) in one terminal.

Cross-platform (Windows, Linux, Jetson). Run from anywhere:

    python scripts/dev.py                 # all four processes
    python scripts/dev.py api web         # a subset
    python scripts/dev.py --demo          # demo mode: SPA, API and worker, see below

Ports: SPA 5173 (open http://localhost:5173), API 8100, Streamlit 8501 under /legacy. The SPA dev server proxies
/api and /legacy, so the browser sees one origin, as it does behind Caddy in production. Ctrl+C stops everything.

Every process gets the repository's ``.env`` (a variable set in the shell wins), as systemd's EnvironmentFile does in
production.

Live events and jobs need Redis (``BF_REDIS_URL``, default redis://127.0.0.1:6379/0). When it is not reachable, the
worker is left out of the default set and the API keeps events in-process (job routes answer 503).

``--demo`` (user decision 16 Nov 2026, demo branch) starts the SPA, the API and the worker for a demonstration to a
new client: ``BF_DEMO=1`` (plant, site, supplier and mine names replaced by ``config/demo.yml``, a demo notice on every
page), the demo's own twin store ``src/storage/demo/twin_demo.sqlite`` (seeded by ``scripts/demo_seed.py`` from the
normal store when missing; ``--reseed`` rebuilds it), Redis database 1 for its jobs and events, no scheduled jobs, no
Streamlit (/legacy is not part of the demo), and the plant's admin tables on the demo store
(``BF_PLANT_DB_URL=twin``: no demo write reaches the plant database).
"""

from __future__ import annotations

import os
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
DEV_KEY_FILE = ROOT / "src" / "storage" / "twin_api" / "jwt_secret.dev"
DEFAULT_REDIS_URL = "redis://127.0.0.1:6379/0"
API_PORT = os.environ.get("BF_API_PORT", "8100")
LEGACY_PORT = os.environ.get("BF_LEGACY_PORT", "8501")
IS_WINDOWS = os.name == "nt"

STREAMLIT_ARGS = ["--server.port", LEGACY_PORT, "--server.baseUrlPath", "legacy", "--server.headless", "true"]


def _streamlit_cmd() -> list[str]:
    # run_streamlit.py runs src/app.py from the repository root and imports torch first on Windows (DLL load order).
    return [sys.executable, str(ROOT / "run_streamlit.py"), *STREAMLIT_ARGS]


def _pnpm() -> str:
    exe = shutil.which("pnpm") or shutil.which("pnpm.cmd")
    if not exe:
        sys.exit("pnpm not found: install Node.js >= 20 and run `corepack enable` (or `npm i -g pnpm`).")
    return exe


PROCESSES = {
    "api": lambda: [
        sys.executable,
        "-m",
        "uvicorn",
        "api.main:app",
        "--app-dir",
        "src",
        "--host",
        "127.0.0.1",
        "--port",
        API_PORT,
        "--reload",
        "--reload-dir",
        "src/api",
        "--reload-dir",
        "src/services",
    ],
    "worker": lambda: [sys.executable, "-m", "worker"],
    "legacy": _streamlit_cmd,
    "web": lambda: [_pnpm(), "--dir", "frontend", "dev"],
}
COLOURS = {"api": "\033[33m", "worker": "\033[35m", "legacy": "\033[36m", "web": "\033[32m"}


def _pump(name: str, proc: subprocess.Popen) -> None:
    tag = f"{COLOURS.get(name, '')}{name:>6}\033[0m |"
    assert proc.stdout is not None
    for line in iter(proc.stdout.readline, ""):
        sys.stdout.write(f"{tag} {line}")
        sys.stdout.flush()


def _dev_jwt_secret() -> str:
    """Session signing key for development, kept in a git-ignored file so sessions survive API reloads."""
    if DEV_KEY_FILE.is_file():
        key = DEV_KEY_FILE.read_text(encoding="utf-8").strip()
        if len(key) >= 32:
            return key
    DEV_KEY_FILE.parent.mkdir(parents=True, exist_ok=True)
    key = secrets.token_hex(32)
    fd = os.open(DEV_KEY_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(key)
    return key


def _reachable(url: str, timeout: float = 0.5) -> bool:
    parts = urlsplit(url)
    try:
        with socket.create_connection((parts.hostname or "127.0.0.1", parts.port or 6379), timeout=timeout):
            return True
    except OSError:
        return False


#: Every scheduled kind's prefix: the demo runs jobs on request only.
DEMO_SKIP_SCHEDULES = "system.,forecast.,twin.,optimiser.,calibration.,learn.,report.,shift.,strata."


def _demo_env(env: dict[str, str], *, reseed: bool) -> dict[str, str]:
    """``env`` for the demo: demo mode, the demo's twin store (seeded when missing), Redis database 1, no schedules."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import demo_seed

    if reseed or not demo_seed.DEMO_DB.is_file():
        source = env.get("BF_TWIN_DB_URL") or env.get("DATABASE_URL") or ""
        if not source or source == "off" or source.startswith("sqlite"):
            sys.exit("--demo: no demo store yet and no store to seed it from (BF_TWIN_DB_URL / DATABASE_URL).")
        demo_seed.DEMO_DB.parent.mkdir(parents=True, exist_ok=True)
        print("seeding the demo store:", demo_seed.seed(source))
    elif created := demo_seed.upgrade():
        print("demo store brought up to date, tables created or rebuilt:", ", ".join(created))
    parts = urlsplit(env.get("BF_REDIS_URL") or DEFAULT_REDIS_URL)
    return env | {
        "BF_DEMO": "1",
        "BF_TWIN_DB_URL": demo_seed.DEMO_URL,
        "BF_REDIS_URL": parts._replace(path="/1").geturl(),
        "BF_WORKER_SKIP_SCHEDULES": DEMO_SKIP_SCHEDULES,
        "BF_WORKER_CATCH_UP": "0",
        "BF_TWIN_OUTBOX": str(demo_seed.DEMO_DB.parent / "outbox.sqlite"),
        # The admin views' plant tables (users, hoppers, burden) on the demo store, which has none: no demo write can
        # reach the plant database (the views answer 503; the demo's Admin leaves out Users anyway).
        "BF_PLANT_DB_URL": "twin",
    }


def _sigterm(signum: int, frame: object) -> None:
    raise KeyboardInterrupt  # stop the children exactly as Ctrl+C does


def main(argv: list[str]) -> int:
    if not IS_WINDOWS:
        signal.signal(signal.SIGTERM, _sigterm)
    demo = "--demo" in argv
    reseed = "--reseed" in argv
    argv = [a for a in argv if a not in ("--demo", "--reseed")]
    names = argv or ([n for n in PROCESSES if n != "legacy"] if demo else list(PROCESSES))
    unknown = [n for n in names if n not in PROCESSES]
    if unknown:
        sys.exit(f"unknown process(es): {', '.join(unknown)}; choose from {', '.join(PROCESSES)}")
    env = {k: v for k, v in dotenv_values(ROOT / ".env").items() if v is not None} | dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), str(ROOT / "furnace_data"), env.get("PYTHONPATH", "")])
    env.setdefault("PYTHONUNBUFFERED", "1")
    if demo:
        env = _demo_env(env, reseed=reseed)
    redis_url = env.get("BF_REDIS_URL") or DEFAULT_REDIS_URL
    if _reachable(redis_url):
        env["BF_REDIS_URL"] = redis_url  # API and worker share the queue and the event stream
    elif not argv and "worker" in names:
        names.remove("worker")
        print(
            f"Redis is not reachable at {redis_url}: the worker is not started, the API keeps events in-process and "
            "the job routes answer 503. Start Redis (Linux: apt install redis-server; Windows: Memurai or WSL) "
            "or set BF_REDIS_URL."
        )
    if {"api", "legacy"} & set(names) and not env.get("BF_API_JWT_SECRET"):
        # One key for both: Streamlit (/legacy) signs in from the API session cookie (SV-6.6, #320).
        env["BF_API_JWT_SECRET"] = _dev_jwt_secret()
    procs: dict[str, subprocess.Popen] = {}
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if IS_WINDOWS else 0
    for name in names:
        procs[name] = subprocess.Popen(
            PROCESSES[name](),
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            creationflags=flags,
            start_new_session=not IS_WINDOWS,
        )
        threading.Thread(target=_pump, args=(name, procs[name]), daemon=True).start()
    legacy = f", Streamlit :{LEGACY_PORT}/legacy" if "legacy" in names else ""
    mode = " (demo)" if demo else ""
    print(f"started: {', '.join(names)} - SPA http://localhost:5173, API :{API_PORT}{legacy}{mode}")
    try:
        while True:
            for name, proc in procs.items():
                code = proc.poll()
                if code is not None:
                    print(f"{name} exited with code {code}; stopping the others")
                    return code or 1
            time.sleep(0.5)
    except KeyboardInterrupt:
        return 0
    finally:
        for proc in procs.values():
            if proc.poll() is None:
                if IS_WINDOWS:
                    proc.send_signal(signal.CTRL_BREAK_EVENT)
                else:
                    os.killpg(proc.pid, signal.SIGTERM)
        for proc in procs.values():
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
