"""Process ownership for simulator, episode and worker subprocesses."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import signal
import subprocess
import sys


def owned_command(command: list[str]) -> list[str]:
    """Arm parent-death cleanup in a fresh interpreter before executing command.

    This avoids preexec_fn, which is unsafe in the threaded benchmark launcher.
    """
    return [sys.executable, str(Path(__file__).resolve()), str(os.getpid()), *command]


def stop_process_group(proc: subprocess.Popen, timeout: float = 10.0) -> None:
    """Stop a child started with start_new_session, including surviving group members."""
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        pass
    finally:
        # The leader can exit while children still hold memory or GPU contexts.
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    proc.wait(timeout=10.0)


def main() -> None:
    parent = int(sys.argv[1])
    if sys.platform == "linux":
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:  # PR_SET_PDEATHSIG
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))
        # The owner may have died before this child armed the signal.
        if os.getppid() != parent:
            os.kill(os.getpid(), signal.SIGKILL)
    command = sys.argv[2:]
    os.execvpe(command[0], command, os.environ)


if __name__ == "__main__":
    main()
