"""Run each generated router in a fresh, restricted macOS Python process."""

import json
import re
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import psutil


def _worker():
    # Start the trusted interpreter first. Restrict it before loading any generated code.
    import contextlib
    import ctypes
    import resource
    import runpy

    paths = [sys.base_prefix, sys.prefix, Path.cwd(), "/System/Library", "/usr/lib",
             "/private/var/db/timezone", "/dev/null", "/dev/random", "/dev/urandom"]
    reads = " ".join(f"(subpath {json.dumps(str(Path(p).resolve()))})" for p in paths)
    profile = f"(version 1)(deny default)(allow sysctl-read)(allow file-read* {reads})"
    error = ctypes.c_char_p()
    sandbox = ctypes.CDLL("/usr/lib/libsandbox.dylib")
    if sandbox.sandbox_init(profile.encode(), 0, ctypes.byref(error)):
        sys.exit(f"Sandbox failed: {error.value!r}")
    resource.setrlimit(resource.RLIMIT_FSIZE, (65536, 65536))
    with contextlib.redirect_stdout(sys.stderr):
        predict = runpy.run_path("solution.py")["predict"]
        with np.load("input.npz") as data:
            ids = predict(data["x_train"], data["y_train"], data["groups"], data["x_eval"],
                          int(sys.argv[1]))
    print(json.dumps(np.asarray(ids).tolist()))


def execute(code, x_train, y_train, groups, x_eval, seed, timeout=60):
    env = dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                         "VECLIB_MAXIMUM_THREADS", "LOKY_MAX_CPU_COUNT"), "1")
    env["JOBLIB_MULTIPROCESSING"] = "0"
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "solution.py").write_text(code)
        np.savez(work / "input.npz", x_train=x_train, y_train=y_train, groups=groups, x_eval=x_eval)
        cmd = [sys.executable, "-IB", str(Path(__file__).resolve()), str(seed)]
        with tempfile.TemporaryFile() as output, tempfile.TemporaryFile() as errors:
            with psutil.Popen(cmd, cwd=work, env=env, stdin=subprocess.DEVNULL,
                              stdout=output, stderr=errors) as proc:
                deadline = time.monotonic() + timeout
                try:
                    while proc.poll() is None:
                        if time.monotonic() > deadline:
                            raise ValueError(f"Router timed out after {timeout}s")
                        if proc.memory_info().rss > (2 << 30):
                            raise ValueError("Router exceeded 2 GiB")
                        time.sleep(0.1)
                except psutil.NoSuchProcess:
                    pass
                finally:
                    if proc.poll() is None:
                        proc.kill()
            if proc.returncode:
                errors.seek(0)
                detail = errors.read(65536).decode(errors="replace").strip()
                if detail.startswith("Sandbox failed"):
                    raise RuntimeError(detail)
                detail = re.sub(r'File "/[^"]*/', 'File "', detail).replace(str(work), "<work>")
                raise ValueError(detail[-800:] or f"Router exited with status {proc.returncode}")
            output.seek(0)
            return np.asarray(json.loads(output.read(65536)))


if __name__ == "__main__":
    _worker()
