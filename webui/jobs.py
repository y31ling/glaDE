"""Run execution: spawn a real terminal, auto-type the command, tail its log.

This is the V0.4 anti-concurrency mechanism. Each run gets its own job directory
(``runs/<id>/``) and log file, so concurrent runs never collide. The command is
run inside a fresh OS terminal window (gnome-terminal under WSLg here, with
fallbacks) and tee'd to ``job.log``; the WebUI streams that log to the browser
over SSE.
"""
from __future__ import annotations

import glob
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Iterator, Optional


def _err(msg: str, code: str) -> ValueError:
    """A ValueError carrying a machine-readable ``code`` so the HTTP layer can
    map it to a status (409 still-running, 404 unknown run, 400 otherwise)."""
    exc = ValueError(msg)
    exc.code = code
    return exc


def _pid_alive(pid) -> bool:
    """True if *pid* is a live process. Used to detect a worker that crashed /
    was killed / OOM'd before writing a terminal status (POSIX; the WSL/macOS
    targets are POSIX). Note: pid reuse can briefly yield a false positive, which
    only delays the SSE stream's terminal detection — never a wrong result."""
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True            # exists but owned by another user (not expected here)
    except OSError:
        return False
    return True


#: seconds a resumed job may sit at 'starting' without a worker pid before
#: it counts as interrupted again (python + engine imports take a few seconds)
_RESUME_START_TIMEOUT = 180.0


def _safe_job_id(job_id) -> bool:
    """Job ids are generated as ``yymmdd_HHMMSS_xxxx``; anything that is not
    ``[A-Za-z0-9_-]+`` cannot name a run directory (path-traversal guard)."""
    return (isinstance(job_id, str) and bool(job_id)
            and all(c.isalnum() or c in "_-" for c in job_id))


def status_from_dir(job_dir: str) -> dict:
    """The status of the run living in *job_dir*, read from its status.json.

    Works without an in-memory :class:`Job`, so past runs (e.g. after a WebUI
    restart) can be inspected and resumed. A worker that crashed / was killed /
    ran out of memory before writing a terminal state would otherwise look
    'running' forever (the SSE stream then hangs to its idle timeout); if its
    pid is gone, the state is reported as 'interrupted'.
    """
    sp = os.path.join(job_dir, "status.json")
    st = {"state": "starting"}
    if os.path.exists(sp):
        try:
            with open(sp, encoding="utf-8") as fh:
                st = json.load(fh)
        except (OSError, ValueError):
            # a torn read mid-write: fall back without the worker_pid so the
            # liveness check below is skipped (next poll re-reads cleanly).
            st = {"state": "starting"}
        if not isinstance(st, dict):
            st = {"state": "starting"}
    if st.get("state") in ("starting", "running"):
        wpid = st.get("worker_pid")
        if wpid is not None and not _pid_alive(wpid):
            st = {**st, "state": "interrupted",
                  "error": "the run process exited before finishing "
                           "(crash, kill, or out-of-memory); see the "
                           "terminal window / job.log for details"}
        elif wpid is None and st.get("resume_pending"):
            # resume() stamped this before spawning the worker; the worker
            # replaces it with its own pid within seconds. A stamp that is
            # still here minutes later means the terminal never started it.
            try:
                age = time.time() - float(st.get("spawned_at") or 0.0)
            except (TypeError, ValueError):
                age = 0.0
            if age > _RESUME_START_TIMEOUT:
                st = {**st, "state": "interrupted",
                      "error": "the resumed worker never started (the "
                               "terminal window failed to launch it?); "
                               "resume it again"}
    return st


@dataclass
class Job:
    id: str
    backend: str
    files: list
    job_dir: str
    log_path: str
    mode: str = "findimage"
    optimizer: Optional[str] = None   # point-source algorithm (findimage/de+mcmc)
    terminal: str = "?"
    pid: Optional[int] = None
    created: str = ""
    resumed: int = 0          # how many times this job was resumed (V0.8.2)
    auto_request: Optional[dict] = None


class JobManager:
    def __init__(self, root: str):
        self.root = os.path.abspath(root)
        self.runs_dir = os.path.join(self.root, "runs")
        os.makedirs(self.runs_dir, exist_ok=True)
        self.jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    # -- environment + command ----------------------------------------------
    def _python(self) -> str:
        venv = os.path.join(self.root, ".venv", "bin", "python")
        if os.path.isfile(os.path.join(self.root, "bootstrap_linux.sh")) and os.path.exists(venv):
            return venv
        return sys.executable

    def _env_exports(self) -> str:
        pythonpath = os.pathsep.join([
            os.path.join(self.root, "glafic2", "python"),
            os.path.join(self.root, "Rhongomyniad"),
            os.path.join(self.root, "tools"),
            self.root,
        ])
        ld = os.path.join(self.root, "deps", "install", "lib")
        return (f"export PYTHONPATH={shlex.quote(pythonpath)}${{PYTHONPATH:+:$PYTHONPATH}}; "
                f"export LD_LIBRARY_PATH={shlex.quote(ld)}${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}; ")

    def _build_command(self, job: Job, force: bool,
                       append_log: bool = False) -> str:
        files_arg = " ".join(shlex.quote(f) for f in job.files)
        force_arg = " --force" if force else ""
        opt_arg = (f" --optimizer {shlex.quote(job.optimizer)}"
                   if job.optimizer else "")
        if job.auto_request is not None:
            # Only the normalized request goes to the worker. In particular a
            # browser upload never becomes a shell argument or a server path.
            path = os.path.join(job.job_dir, "auto_request.json")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(job.auto_request, fh, allow_nan=False)
            opt_arg = f" --auto-request {shlex.quote(path)}"
        run = (f"{shlex.quote(self._python())} -u "
               f"{shlex.quote(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'runjob.py'))} "
               f"--backend {shlex.quote(job.backend)} --mode {shlex.quote(job.mode)} "
               f"--out {shlex.quote(job.job_dir)} "
               f"--files {files_arg}{opt_arg}{force_arg}")
        # cd, set env, run, tee to log, keep the window open afterwards.
        # A resumed run appends (tee -a) so the log keeps the whole history.
        tee = "tee -a" if append_log else "tee"
        return (f"cd {shlex.quote(self.root)}; {self._env_exports()}"
                f"{run} 2>&1 | {tee} {shlex.quote(job.log_path)}; "
                f"echo; echo '[GLADE job finished — press Enter to close]'; read _")

    # -- terminal spawning ---------------------------------------------------
    def _spawn_terminal(self, bash_cmd: str, title: str):
        # macOS: there is no gnome-terminal/x-terminal-emulator. Open Terminal.app
        # on a throwaway .command script (avoids AppleScript quoting issues) so a
        # real window pops up just like the Linux path; the job still tees to
        # job.log, which the WebUI streams over SSE. This branch only runs on
        # macOS, so the Linux behaviour below is untouched.
        if sys.platform == "darwin":
            fd, script_path = tempfile.mkstemp(prefix="glade_", suffix=".command")
            with os.fdopen(fd, "w") as fh:
                fh.write("#!/bin/bash\n")
                fh.write(f"# {title}\n")
                fh.write(bash_cmd + "\n")
            os.chmod(script_path, 0o755)
            p = subprocess.Popen(["open", "-a", "Terminal", script_path])
            return "Terminal.app", p.pid
        graphical = os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
        if graphical and shutil.which("gnome-terminal"):
            p = subprocess.Popen(
                ["gnome-terminal", "--title", title, "--", "bash", "-lc", bash_cmd])
            return "gnome-terminal", p.pid
        if graphical and shutil.which("x-terminal-emulator"):
            p = subprocess.Popen(
                ["x-terminal-emulator", "-T", title, "-e", "bash", "-lc", bash_cmd])
            return "x-terminal-emulator", p.pid
        if graphical and shutil.which("xterm"):
            p = subprocess.Popen(["xterm", "-T", title, "-e", "bash", "-lc", bash_cmd])
            return "xterm", p.pid
        if shutil.which("tmux"):
            subprocess.Popen(["tmux", "new-session", "-d", "-s", title, bash_cmd])
            return "tmux", None
        # last resort: detached background process (no visible window)
        p = subprocess.Popen(["bash", "-lc", bash_cmd], start_new_session=True,
                             stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return "detached", p.pid

    # -- public API ----------------------------------------------------------
    def start(self, backend: str, files: list, mode: str = "findimage",
              force: bool = False, optimizer: Optional[str] = None,
              auto_request: Optional[dict] = None) -> Job:
        job_id = (datetime.now().strftime("%y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:4])
        job_dir = os.path.join(self.runs_dir, job_id)
        os.makedirs(job_dir, exist_ok=True)
        log_path = os.path.join(job_dir, "job.log")
        open(log_path, "w").close()  # create empty log immediately for tailing

        job = Job(id=job_id, backend=backend, files=list(files), job_dir=job_dir,
                  log_path=log_path, mode=mode, optimizer=optimizer, auto_request=auto_request,
                  created=datetime.now().isoformat(timespec="seconds"))
        bash_cmd = self._build_command(job, force)
        job.terminal, job.pid = self._spawn_terminal(bash_cmd, f"GLADE {job_id}")
        with self._lock:
            self.jobs[job_id] = job
        return job

    def get(self, job_id: str) -> Optional[Job]:
        return self.jobs.get(job_id)

    def job_dir(self, job_id: str) -> Optional[str]:
        """The directory of *job_id* (in memory or on disk), or None when the
        id is malformed / escapes ``runs/``. The directory need not exist."""
        job = self.jobs.get(job_id)
        if job is not None:
            return job.job_dir
        if not _safe_job_id(job_id):
            return None
        d = os.path.abspath(os.path.join(self.runs_dir, job_id))
        if not d.startswith(os.path.abspath(self.runs_dir) + os.sep):
            return None
        return d

    def status(self, job_id: str) -> dict:
        job = self.jobs.get(job_id)
        if job is not None:
            return status_from_dir(job.job_dir)
        # not in memory (e.g. the WebUI was restarted): fall back to the run
        # directory on disk so past runs can still be inspected / resumed.
        d = self.job_dir(job_id)
        if d and os.path.exists(os.path.join(d, "status.json")):
            return status_from_dir(d)
        return {"state": "unknown"}

    # -- autosave / resume (V0.8.2) -----------------------------------------
    @staticmethod
    def _checkpoints(job_dir: str) -> list:
        """The resume artefacts present in *job_dir* (relative names)."""
        found = []
        try:
            if os.path.isfile(os.path.join(job_dir, "autosave", "checkpoint.pkl")):
                found.append("autosave/checkpoint.pkl")
            ft = sorted(glob.glob(os.path.join(job_dir, "autosave", "ft_*.pkl")))
            found += ["autosave/" + os.path.basename(f) for f in ft]
            if os.path.isfile(os.path.join(job_dir, "mcmc_chain.h5")):
                found.append("mcmc_chain.h5")
        except OSError:
            return []
        return found

    @staticmethod
    def _dir_sort_key(job_dir: str) -> float:
        """Newest-first ordering: the job-id timestamp prefix when it parses,
        else the directory mtime (both are epoch seconds)."""
        name = os.path.basename(job_dir)
        try:
            return datetime.strptime(name[:13], "%y%m%d_%H%M%S").timestamp()
        except (ValueError, TypeError):
            pass
        try:
            return os.path.getmtime(job_dir)
        except OSError:
            return 0.0

    def resumable(self) -> list:
        """Runs that hold an optimizer autosave / MCMC chain and did not finish.

        Newest first. A malformed run directory is skipped, never raised on.
        """
        out = []
        try:
            names = os.listdir(self.runs_dir)
        except OSError:
            return out
        for name in names:
            d = os.path.join(self.runs_dir, name)
            try:
                if not os.path.isdir(d) or not self._checkpoints(d):
                    continue
                st = status_from_dir(d)
                if st.get("state") == "done":
                    continue
                try:
                    created = datetime.fromtimestamp(
                        os.path.getmtime(d)).isoformat(timespec="seconds")
                except OSError:
                    created = ""
                out.append({
                    "id": name,
                    "state": st.get("state") or "unknown",
                    "backend": st.get("backend"),
                    "mode": st.get("mode"),
                    "optimizer": st.get("optimizer"),
                    "files": list(st.get("files") or []),
                    "loss": st.get("loss"),
                    "autosave": st.get("autosave") or None,
                    "resume_count": int(st.get("resume_count") or 0),
                    "created": created,
                    # a live worker must not be resumed (two writers, one dir)
                    "running": st.get("state") in ("starting", "running"),
                })
            except (OSError, ValueError, TypeError):
                continue                      # never let one bad dir break the list
        out.sort(key=lambda r: self._dir_sort_key(os.path.join(self.runs_dir, r["id"])),
                 reverse=True)
        return out

    def resume(self, job_id: str) -> Job:
        """Re-spawn the worker for *job_id* into its existing job directory.

        ``webui/runjob.py`` picks the autosave up by itself (no ``--fresh``);
        the log is appended to, so the SSE replay keeps the earlier output.
        """
        job_dir = self.job_dir(job_id)
        if job_dir is None or not os.path.isdir(job_dir):
            raise _err(f"no such run: {job_id}", "unknown")
        if not self._checkpoints(job_dir):
            raise _err(f"run {job_id} has no autosave to resume from "
                       f"(no autosave/checkpoint.pkl, autosave/ft_*.pkl or "
                       f"mcmc_chain.h5)", "no_checkpoint")
        st = status_from_dir(job_dir)
        if st.get("state") in ("starting", "running"):
            raise _err(f"run {job_id} is still running — stop it before "
                       f"resuming", "running")
        job = self.jobs.get(job_id)
        if job is None:
            files = [f for f in (st.get("files") or []) if isinstance(f, str)]
            if not files:
                raise _err(f"cannot resume {job_id}: its status.json does not "
                           f"record the input files", "no_files")
            try:
                created = datetime.fromtimestamp(
                    os.path.getmtime(job_dir)).isoformat(timespec="seconds")
            except OSError:
                created = ""
            auto = st.get("auto_request")
            job = Job(id=job_id, backend=(auto or {}).get("backend") or st.get("backend") or "cpu",
                      files=files, auto_request=auto,
                      job_dir=job_dir, log_path=os.path.join(job_dir, "job.log"),
                      mode="findimage" if auto else st.get("mode") or "findimage",
                      optimizer=None if auto else st.get("optimizer") or None,
                      created=created,
                      resumed=int(st.get("resume_count") or 0))
        # Stamp the resume into status.json BEFORE spawning: the old file
        # still says 'running' with a dead pid, so until the new worker
        # writes its own status the SSE tail would end at once ('interrupted')
        # and a second resume click would spawn a second worker into the
        # same directory. 'starting' + no pid + resume_pending reads as alive
        # for _RESUME_START_TIMEOUT seconds (see status_from_dir).
        try:
            cur = st if isinstance(st, dict) else {}
            cur = {k: v for k, v in cur.items()
                   if k not in ("worker_pid", "error", "errors")}
            cur.update({"state": "starting", "resume_pending": True,
                        "spawned_at": time.time()})
            with open(os.path.join(job_dir, "status.json"), "w",
                      encoding="utf-8") as fh:
                json.dump(cur, fh, indent=2)
        except (OSError, TypeError, ValueError):
            pass
        # --force is inert in runjob.py; a resume never re-asks about defaults.
        bash_cmd = self._build_command(job, True, append_log=True)
        job.terminal, job.pid = self._spawn_terminal(bash_cmd, f"GLADE {job_id} (resume)")
        job.resumed += 1
        with self._lock:
            self.jobs[job_id] = job
        return job

    def _is_finished(self, job: Job) -> bool:
        return self.status(job.id).get("state") in ("done", "error", "interrupted")

    def tail(self, job_id: str, idle_timeout: float = 1800.0) -> Iterator[str]:
        """Yield log lines as they are written, ending when the job finishes."""
        job = self.jobs.get(job_id)
        if job is None:
            return
        # wait briefly for the log to appear
        waited = 0.0
        while not os.path.exists(job.log_path) and waited < 10:
            time.sleep(0.2)
            waited += 0.2

        last_activity = time.time()
        with open(job.log_path, "r", encoding="utf-8", errors="replace") as fh:
            while True:
                line = fh.readline()
                if line:
                    last_activity = time.time()
                    yield line.rstrip("\n")
                    continue
                # no new data
                if self._is_finished(job):
                    # drain any final bytes then stop
                    rest = fh.read()
                    for ln in rest.splitlines():
                        yield ln
                    return
                if time.time() - last_activity > idle_timeout:
                    yield "[stream timed out — the job may still be running in its terminal]"
                    return
                time.sleep(0.2)
