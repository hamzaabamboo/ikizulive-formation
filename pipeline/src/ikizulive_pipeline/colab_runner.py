from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

COLAB_BIN = Path.home() / ".local" / "bin" / "colab"
LEDGER = Path(os.environ.get(
    "COLAB_LEDGER_SCRIPT",
    Path.home() / ".awesome-agent/shared/local-skills/colab-gpu/scripts/colab_ledger.py",
))
MIN_BALANCE_CU = 50.0
POLL_SECONDS = 30
UPLOAD_ATTEMPTS = 3
UPLOAD_RETRY_SECONDS = 10
EXEC_GRACE_SECONDS = 30
ENV = {**os.environ, "DO_NOT_TRACK": "1"}


def colab(*args: str, check: bool = True, timeout: float | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(COLAB_BIN), "--auth", "adc", *args],
        check=check, capture_output=True, text=True, env=ENV, timeout=timeout,
    )


def ledger(label: str) -> str:
    out = subprocess.run(
        [sys.executable, str(LEDGER), "snapshot", label],
        check=True, capture_output=True, text=True,
    )
    return out.stdout.strip()


def balance_cu() -> float:
    out = colab("usage").stdout
    match = re.search(r"balance:\s*([\d.]+)", out)
    if not match:
        raise RuntimeError(f"Cannot parse colab usage output: {out!r}")
    return float(match.group(1))


class ColabSession:
    def __init__(self, name: str, gpu: str = "T4", reuse: bool = False):
        self.name = name
        self.gpu = gpu
        self.reuse = reuse
        self.started_at = 0.0
        self.start_balance = 0.0
        self.report: dict = {}

    def __enter__(self) -> ColabSession:
        if self.reuse:
            if self.name not in colab("sessions").stdout:
                raise RuntimeError(f"Colab session {self.name} to reuse is not running")
            self.report = {"session": self.name, "reused": True}
            return self
        self.start_balance = balance_cu()
        if self.start_balance < MIN_BALANCE_CU:
            raise RuntimeError(f"Colab balance {self.start_balance} CU is under {MIN_BALANCE_CU}; ask the user first")
        ledger(f"{self.name}:start")
        colab("new", "-s", self.name, "--gpu", self.gpu)
        self.started_at = time.time()
        return self

    def __exit__(self, *exc: object) -> None:
        if self.reuse:
            return
        try:
            colab("stop", "-s", self.name, check=False)
            sessions = colab("sessions", check=False).stdout
            if self.name in sessions:
                raise RuntimeError(f"Colab session {self.name} still listed after stop")
        finally:
            ledger(f"{self.name}:stop")
            end_balance = balance_cu()
            self.report = {
                "session": self.name,
                "accelerator": self.gpu,
                "hours": round((time.time() - self.started_at) / 3600.0, 3),
                "balance_start": self.start_balance,
                "balance_end": end_balance,
                "cu_spent": round(self.start_balance - end_balance, 2),
            }
            print(json.dumps(self.report), flush=True)

    def upload(self, local: Path, remote: str) -> None:
        parent = remote.rsplit("/", 1)[0]
        subprocess.run(
            [str(COLAB_BIN), "--auth", "adc", "exec", "-s", self.name],
            input=f"import os;os.makedirs({parent!r},exist_ok=True)", check=True, capture_output=True, text=True, env=ENV,
        )
        for attempt in range(UPLOAD_ATTEMPTS):
            result = colab("upload", "-s", self.name, str(local), remote, check=False)
            if result.returncode == 0:
                return
            time.sleep(UPLOAD_RETRY_SECONDS * (attempt + 1))
        raise RuntimeError(f"upload of {local} failed after {UPLOAD_ATTEMPTS} attempts: {result.stderr or result.stdout}")

    def download(self, remote: str, local: Path) -> None:
        local.parent.mkdir(parents=True, exist_ok=True)
        colab("download", "-s", self.name, remote, str(local))

    def install(self, *packages: str) -> None:
        colab("install", "-s", self.name, *packages)

    def sh(self, command: str, timeout: float = 600) -> str:
        code = f"import subprocess;r=subprocess.run({command!r},shell=True,capture_output=True,text=True);print(r.stdout+r.stderr)"
        out = subprocess.run(
            [str(COLAB_BIN), "--auth", "adc", "exec", "-s", self.name, "--timeout", str(timeout)],
            input=code, check=True, capture_output=True, text=True, env=ENV, timeout=timeout + EXEC_GRACE_SECONDS,
        )
        return out.stdout

    def run_detached(self, script: str, workdir: str, label: str, max_minutes: float) -> None:
        tag = f"{label}-{os.getpid()}-{int(time.time())}"
        log, done, fail = f"{workdir}/{tag}.log", f"{workdir}/{tag}.done", f"{workdir}/{tag}.fail"
        wrapped = f"cd {workdir} && rm -f {done} {fail} && ({script}) > {log} 2>&1 && touch {done} || touch {fail}"
        self.sh(f"nohup sh -c {shlex.quote(wrapped)} > /dev/null 2>&1 &", timeout=60)
        deadline = time.time() + max_minutes * 60
        last = ""
        while time.time() < deadline:
            time.sleep(POLL_SECONDS)
            probe = (
                f"if [ -f {done} ]; then echo STATE=DONE; elif [ -f {fail} ]; then echo STATE=FAIL; "
                f"else echo STATE=RUN; fi; tail -n 1 {log}"
            )
            try:
                lines = self.sh(probe, timeout=60).strip().splitlines()
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as err:
                print(f"[{label}] probe failed, retrying: {type(err).__name__}", flush=True)
                continue
            state = lines[0] if lines else "STATE=RUN"
            tail = lines[-1] if len(lines) > 1 else ""
            if tail != last:
                print(f"[{label}] {tail}", flush=True)
                last = tail
            if state == "STATE=DONE":
                return
            if state == "STATE=FAIL":
                raise RuntimeError(f"remote job {label} failed:\n{self.sh(f'tail -n 40 {log}')}")
        raise TimeoutError(f"remote job {label} exceeded {max_minutes} minutes")
