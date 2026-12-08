"""Regression checks for children surviving a failed benchmark owner."""

import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest

from hexashell.process import owned_command, stop_process_group


def wait_for(predicate):
    deadline = time.monotonic() + 10
    while not predicate():
        assert time.monotonic() < deadline, "process lifecycle check timed out"
        time.sleep(0.02)


def live(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().split(") ", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


@pytest.mark.skipif(sys.platform != "linux", reason="Linux parent-death signal")
@pytest.mark.parametrize("signal_number", [signal.SIGTERM, signal.SIGKILL])
def test_owner_death_stops_separate_sessions_and_worker(tmp_path, signal_number):
    # Match batch -> pool -> episode -> worker, each in a new session.
    worker_file = tmp_path / "worker"
    episode_file = tmp_path / "episode"
    pool_file = tmp_path / "pool"
    worker = "import time; time.sleep(120)"
    episode = (
        "from hexashell.process import owned_command; import subprocess,sys,time; from pathlib import Path; "
        f"p=subprocess.Popen(owned_command([sys.executable,'-c',{worker!r}]),start_new_session=True); "
        f"Path({str(worker_file)!r}).write_text(str(p.pid)); time.sleep(120)"
    )
    pool = (
        "from hexashell.process import owned_command; import subprocess,sys,time; from pathlib import Path; "
        f"p=subprocess.Popen(owned_command([sys.executable,'-c',{episode!r}]),start_new_session=True); "
        f"Path({str(episode_file)!r}).write_text(str(p.pid)); time.sleep(120)"
    )
    owner_code = (
        "from hexashell.process import owned_command; import subprocess,sys,time; from pathlib import Path; "
        f"p=subprocess.Popen(owned_command([sys.executable,'-c',{pool!r}]),start_new_session=True); "
        f"Path({str(pool_file)!r}).write_text(str(p.pid)); time.sleep(120)"
    )
    owner = subprocess.Popen([sys.executable, "-c", owner_code], start_new_session=True)
    try:
        wait_for(worker_file.exists)
        pids = [int(p.read_text()) for p in (pool_file, episode_file, worker_file)]
        assert all(live(pid) for pid in pids)
        os.kill(owner.pid, signal_number)
        owner.wait(timeout=5)
        wait_for(lambda: all(not live(pid) for pid in pids))
    finally:
        stop_process_group(owner)
        for path in (pool_file, episode_file, worker_file):
            if path.exists():
                try:
                    os.killpg(int(path.read_text()), signal.SIGKILL)
                except ProcessLookupError:
                    pass


def test_group_cleanup_includes_children_after_leader_exits(tmp_path):
    child_file = tmp_path / "child"
    child = "import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); time.sleep(120)"
    code = (
        "import subprocess,sys; from pathlib import Path; "
        f"p=subprocess.Popen([sys.executable,'-c',{child!r}]); "
        f"Path({str(child_file)!r}).write_text(str(p.pid))"
    )
    owner = subprocess.Popen([sys.executable, "-c", code], start_new_session=True)
    try:
        owner.wait(timeout=5)
        pid = int(child_file.read_text())
        assert live(pid)
        stop_process_group(owner, timeout=0.1)
        wait_for(lambda: not live(pid))
    finally:
        stop_process_group(owner)


def test_stop_escalates_when_process_ignores_term(tmp_path):
    ready = tmp_path / "ready"
    code = ("import signal,time; from pathlib import Path; "
            "signal.signal(signal.SIGTERM,signal.SIG_IGN); "
            f"Path({str(ready)!r}).touch(); time.sleep(120)")
    proc = subprocess.Popen(owned_command([sys.executable, "-c", code]), start_new_session=True)
    try:
        wait_for(ready.exists)
        stop_process_group(proc, timeout=0.1)
        assert proc.returncode == -signal.SIGKILL
    finally:
        stop_process_group(proc)
