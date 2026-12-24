"""Run workload on owned process group and cleanup"""
import os
import resource
import signal
import subprocess
import sys
from .supervisor import workload_environment



def main() -> int:
    # ./process_guard.py file_lock_fd ...
    if len(sys.argv) < 3: return 2
    try: worker_lock = int(sys.argv[1])
    except ValueError: return 2
    cmd = sys.argv[2:]
    peak_rss_fd = os.environ.pop("YERVIOLA_PEAK_RSS_FD", "")
    try: peak_rss_fd = int(peak_rss_fd) if peak_rss_fd else None
    except ValueError: return 2
    child = None
    def _kill_group(_signum, _frame) -> None:
        try: os.killpg(os.getpgrp(), signal.SIGKILL)
        finally: os._exit(128 + signal.SIGKILL)
    signal.signal(signal.SIGUSR1, _kill_group)
    def stop_child(_signum, _frame) -> None:
        if child is not None:
            try: child.kill()
            except ProcessLookupError: pass
    signal.signal(signal.SIGTERM, stop_child) # Add ctrl+c handler
    pass_fds = (worker_lock,) if worker_lock >= 0 else ()
    try: child = subprocess.Popen(cmd, pass_fds=pass_fds, env=workload_environment())
    except OSError: return 127
    ecode = child.wait()
    if peak_rss_fd is not None:
        try:
            peak_rss_bytes = max(0, int(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)) * 1024
            os.write(peak_rss_fd, str(peak_rss_bytes).encode("ascii")[:32])
        except (OSError, ValueError): pass
        finally: os.close(peak_rss_fd)
    return ecode if ecode >= 0 else 128 - ecode
    
if __name__ == "__main__": raise SystemExit(main())