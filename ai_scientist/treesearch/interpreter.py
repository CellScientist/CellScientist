"""
Python interpreter for executing code snippets and capturing their output.
Supports:
- captures stdout and stderr
- captures exceptions and stack traces
- limits execution time
"""

import logging
import multiprocessing as mp
import os
import queue
import re
import shutil
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from multiprocessing.queues import Queue
from pathlib import Path

import humanize
from dataclasses_json import DataClassJsonMixin
from ai_scientist.observability import record_experiment

logger = logging.getLogger("ai-scientist")

MAX_GENERATED_FILE_BYTES_ENV = "AI_SCIENTIST_MAX_GENERATED_FILE_BYTES"
DEFAULT_MAX_GENERATED_FILE_BYTES = 16 * 1024**3


@dataclass
class ExecutionResult(DataClassJsonMixin):
    """
    Result of executing a code snippet in the interpreter.
    Contains the output, execution time, and exception information.
    """

    term_out: list[str]
    exec_time: float
    exc_type: str | None
    exc_info: dict | None = None
    exc_stack: list[tuple] | None = None


def exception_summary(e, working_dir, exec_file_name, format_tb_ipython):
    """Generates a string that summarizes an exception and its stack trace (either in standard python repl or in IPython format)."""
    if format_tb_ipython:
        import IPython.core.ultratb

        tb = IPython.core.ultratb.VerboseTB(tb_offset=1, color_scheme="NoColor")
        tb_str = str(tb.text(*sys.exc_info()))
    else:
        tb_lines = traceback.format_exception(e)
        # skip parts of stack trace in weflow code
        tb_str = "".join(
            [l for l in tb_lines if "treesearch/" not in l and "importlib" not in l]
        )

    # replace whole path to file with just filename (to remove agent workspace dir)
    tb_str = tb_str.replace(str(working_dir / exec_file_name), exec_file_name)

    exc_info = {}
    if hasattr(e, "args"):
        exc_info["args"] = [str(i) for i in e.args]
    for att in ["name", "msg", "obj"]:
        if hasattr(e, att):
            exc_info[att] = str(getattr(e, att))

    tb = traceback.extract_tb(e.__traceback__)
    exc_stack = [(t.filename, t.lineno, t.name, t.line) for t in tb]

    return tb_str, e.__class__.__name__, exc_info, exc_stack


class RedirectQueue:
    def __init__(self, queue):
        self.queue = queue

    def write(self, msg):
        self.queue.put(msg)

    def flush(self):
        pass


class Interpreter:
    def __init__(
        self,
        working_dir: Path | str,
        timeout: int = 3600,
        format_tb_ipython: bool = False,
        agent_file_name: str = "runfile.py",
        env_vars: dict[str, str] | None = None,
    ):
        """
        Simulates a standalone Python REPL with an execution time limit.

        Args:
            working_dir (Path | str): working directory of the agent
            timeout (int, optional): Timeout for each code execution step. Defaults to 3600.
            format_tb_ipython (bool, optional): Whether to use IPython or default python REPL formatting for exceptions. Defaults to False.
            agent_file_name (str, optional): The name for the agent's code file. Defaults to "runfile.py".
            env_vars (dict[str, str], optional): Environment variables to set in the child process. Defaults to {}.
        """
        # this really needs to be a path, otherwise causes issues that don't raise exc
        self.working_dir = Path(working_dir).resolve()
        if not self.working_dir.exists():
            raise FileNotFoundError(
                f"Working directory {self.working_dir} does not exist"
            )
        self.timeout = timeout
        self.format_tb_ipython = format_tb_ipython
        self.agent_file_name = agent_file_name
        self.process: mp.Process | None = None
        self.env_vars = dict(env_vars or {})
        # Scientific imports can initialize GNU OpenMP in the worker before
        # the REPL is created. Forking that process is unsafe and may terminate
        # the child without a Python exception, so use a fresh interpreter.
        # On POSIX, forkserver avoids both unsafe OpenMP inheritance (plain
        # fork) and nested-main-module bootstrap issues (spawn from a
        # ProcessPool worker). Windows/macOS callers can override this with
        # AI_SCIENTIST_INTERPRETER_START_METHOD=spawn.
        default_start_method = "forkserver" if os.name == "posix" else "spawn"
        start_method = os.environ.get(
            "AI_SCIENTIST_INTERPRETER_START_METHOD", default_start_method
        )
        try:
            self._mp_context = mp.get_context(start_method)
        except ValueError as exc:
            raise ValueError(
                f"unsupported interpreter multiprocessing start method: {start_method!r}"
            ) from exc

    def child_proc_setup(self, result_outq: Queue) -> None:
        # disable all warnings (before importing anything)
        import shutup

        shutup.mute_warnings()

        for key, value in self.env_vars.items():
            os.environ[key] = value

        os.chdir(str(self.working_dir))

        # this seems to only  benecessary because we're exec'ing code from a string,
        # a .py file should be able to import modules from the cwd anyway
        sys.path.append(str(self.working_dir))

        # capture stdout and stderr
        # trunk-ignore(mypy/assignment)
        sys.stdout = sys.stderr = RedirectQueue(result_outq)

    def _run_session(
        self, code_inq: Queue, result_outq: Queue, event_outq: Queue
    ) -> None:
        self.child_proc_setup(result_outq)

        global_scope: dict = {}
        while True:
            code = code_inq.get()
            os.chdir(str(self.working_dir))
            with open(self.agent_file_name, "w") as f:
                f.write(code)

            event_outq.put(("state:ready",))
            try:
                exec(compile(code, self.agent_file_name, "exec"), global_scope)
            except BaseException as e:
                tb_str, e_cls_name, exc_info, exc_stack = exception_summary(
                    e,
                    self.working_dir,
                    self.agent_file_name,
                    self.format_tb_ipython,
                )
                result_outq.put(tb_str)
                if e_cls_name == "KeyboardInterrupt":
                    e_cls_name = "TimeoutError"

                event_outq.put(("state:finished", e_cls_name, exc_info, exc_stack))
            else:
                event_outq.put(("state:finished", None, None, None))

            # put EOF marker to indicate that we're done
            result_outq.put("<|EOF|>")

    def create_process(self) -> None:
        # we use three queues to communicate with the child process:
        # - code_inq: send code to child to execute
        # - result_outq: receive stdout/stderr from child
        # - event_outq: receive events from child (e.g. state:ready, state:finished)
        # trunk-ignore(mypy/var-annotated)
        self.code_inq = self._mp_context.Queue()
        self.result_outq = self._mp_context.Queue()
        self.event_outq = self._mp_context.Queue()
        self.process = self._mp_context.Process(
            target=self._run_session,
            args=(self.code_inq, self.result_outq, self.event_outq),
        )
        self.process.start()

    def _drain_queues(self):
        """Quickly drain all in-flight messages to prevent blocking."""
        while not self.result_outq.empty():
            try:
                self.result_outq.get_nowait()
            except Exception:
                break

        while not self.event_outq.empty():
            try:
                self.event_outq.get_nowait()
            except Exception:
                break

        while not self.code_inq.empty():
            try:
                self.code_inq.get_nowait()
            except Exception:
                break

    def cleanup_session(self):
        if self.process is None:
            return
        process = self.process
        # Detach the handle first so cleanup remains idempotent if a caller
        # invokes it again while handling an execution error.
        self.process = None  # type: ignore

        try:
            # Give the child process a chance to terminate gracefully.
            if process.is_alive():
                process.terminate()
            self._drain_queues()
            process.join(timeout=2)

            # A child can still be unwinding native resources after terminate;
            # force-kill it and wait again before touching multiprocessing state.
            if process.is_alive():
                logger.warning(
                    "Child process failed to terminate gracefully, killing it.."
                )
                process.kill()
                self._drain_queues()
                process.join(timeout=5)

            # multiprocessing.Process.close() raises ValueError while the
            # process is alive. Never let that cleanup race abort the pipeline.
            if process.is_alive():
                logger.error(
                    "Child process remained alive after forced termination; "
                    "deferring Process.close() to avoid aborting the worker."
                )
                return
            process.close()
        except Exception:
            # Cleanup is best-effort and must not mask the experiment result or
            # prevent the search manager from handling another candidate.
            logger.exception("Error while cleaning up interpreter child process")

    def run(
        self,
        code: str,
        reset_session=True,
        run_label: str = "code",
    ) -> ExecutionResult:
        """Execute code and persist the full raw execution record."""
        started = time.perf_counter()
        try:
            result = self._run(code, reset_session=reset_session)
        except BaseException as exc:
            record_experiment(
                label=run_label,
                code=code,
                result={
                    "status": "raised",
                    "exception_type": type(exc).__name__,
                    "exception": str(exc),
                },
                duration_s=time.perf_counter() - started,
                working_dir=self.working_dir,
                timeout=self.timeout,
            )
            raise
        record_experiment(
            label=run_label,
            code=code,
            result=result,
            duration_s=time.perf_counter() - started,
            working_dir=self.working_dir,
            timeout=self.timeout,
        )
        return result

    def _run(self, code: str, reset_session=True) -> ExecutionResult:
        """
        Execute the provided Python command in a separate process and return its output.

        Parameters:
            code (str): Python code to execute.
            reset_session (bool, optional): Whether to reset the interpreter session before executing the code. Defaults to True.

        Returns:
            ExecutionResult: Object containing the output and metadata of the code execution.

        """

        logger.debug(f"REPL is executing code (reset_session={reset_session})")

        if reset_session:
            return self._run_subprocess(code)

        # Interactive state is retained only for explicit callers. Pipeline
        # candidates are independent and use the subprocess path above.
        if self.process is None:
            raise RuntimeError(
                "interactive execution requires an active interpreter session"
            )

        if not self.process.is_alive():
            raise RuntimeError("interactive interpreter session is not alive")

        self.code_inq.put(code)

        # wait for child to actually start execution (we don't want interrupt child setup)
        try:
            state = self.event_outq.get(timeout=10)
        except queue.Empty:
            msg = "REPL child process failed to start execution"
            logger.critical(msg)
            while not self.result_outq.empty():
                logger.error(f"REPL output queue dump: {self.result_outq.get()}")
            raise RuntimeError(msg) from None
        if state[0] != "state:ready":
            raise RuntimeError(f"REPL child entered an unexpected state: {state}")
        start_time = time.time()

        while True:
            try:
                # check if the child is done
                state = self.event_outq.get(timeout=1)  # wait for state:finished
                if state[0] != "state:finished":
                    raise RuntimeError(
                        f"REPL child entered an unexpected terminal state: {state}"
                    )
                exec_time = time.time() - start_time
                break
            except queue.Empty:
                # We have not heard back from the child. Detect an unexpected
                # exit before checking the execution deadline.
                if not self.process.is_alive():
                    msg = "REPL child process died unexpectedly"
                    logger.critical(msg)
                    while not self.result_outq.empty():
                        logger.error(
                            f"REPL output queue dump: {self.result_outq.get()}"
                        )
                    raise RuntimeError(msg) from None

                # child is alive and still executing -> check if we should sigint..
                if self.timeout is None:
                    continue
                running_time = time.time() - start_time
                if running_time > self.timeout:
                    if not reset_session:
                        raise RuntimeError(
                            "execution timed out in an interactive session; reset_session is required"
                        )
                    logger.warning("Execution deadline reached; terminating child process")
                    self.cleanup_session()
                    state = ("state:finished", "TimeoutError", {}, [])
                    exec_time = self.timeout
                    break

        output: list[str] = []
        e_cls_name, exc_info, exc_stack = state[1:]

        if e_cls_name != "TimeoutError":
            # The child posts state:finished immediately before the EOF marker.
            # Queue feeder failure must not turn that small race into an
            # unbounded block, so cap the drain independently of code runtime.
            eof_deadline = time.monotonic() + 5.0
            while time.monotonic() < eof_deadline:
                try:
                    item = self.result_outq.get(timeout=0.25)
                except queue.Empty:
                    continue
                if item == "<|EOF|>":
                    break
                output.append(item)
            else:
                logger.warning("Timed out waiting for interpreter output EOF marker")

        if e_cls_name == "TimeoutError":
            output.append(
                f"TimeoutError: Execution exceeded the time limit of {humanize.naturaldelta(self.timeout)}"
            )
        else:
            output.append(
                f"Execution time: {humanize.naturaldelta(exec_time)} seconds (time limit is {humanize.naturaldelta(self.timeout)})."
            )
        return ExecutionResult(output, exec_time, e_cls_name, exc_info, exc_stack)

    def _run_subprocess(self, code: str) -> ExecutionResult:
        """Execute one independent candidate in a fresh Python interpreter.

        The search workers already run inside a ProcessPool and import native
        NumPy/Scanpy/scVI libraries. Creating another multiprocessing child
        there either inherits unsafe OpenMP state or requires nested bootstrap
        machinery. A direct subprocess is a clean process boundary and matches
        the pipeline's reset-on-every-node execution contract.
        """
        script_path = self.working_dir / self.agent_file_name
        script_path.write_text(code, encoding="utf-8")
        env = os.environ.copy()
        env.update({key: str(value) for key, value in self.env_vars.items() if value is not None})
        env["PYTHONUNBUFFERED"] = "1"
        try:
            max_file_bytes = int(
                env.get(
                    MAX_GENERATED_FILE_BYTES_ENV,
                    str(DEFAULT_MAX_GENERATED_FILE_BYTES),
                )
            )
        except ValueError as exc:
            raise ValueError(
                f"{MAX_GENERATED_FILE_BYTES_ENV} must be an integer number of bytes"
            ) from exc
        command = [sys.executable, str(script_path)]
        prlimit = shutil.which("prlimit") if os.name == "posix" else None
        if max_file_bytes > 0 and prlimit:
            # Limit each newly written file without constraining input size or
            # aggregate dataset reads. This stops accidental categorical
            # Cartesian products from exhausting shared storage.
            command = [
                prlimit,
                f"--fsize={max_file_bytes}:{max_file_bytes}",
                "--",
                *command,
            ]
        started = time.monotonic()
        try:
            completed = subprocess.run(
                command,
                cwd=self.working_dir,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                timeout=self.timeout,
                check=False,
            )
            exec_time = time.monotonic() - started
        except subprocess.TimeoutExpired as exc:
            exec_time = time.monotonic() - started
            captured = exc.stdout or ""
            if isinstance(captured, bytes):
                captured = captured.decode("utf-8", errors="replace")
            output = str(captured).splitlines(keepends=True)
            output.append(
                f"TimeoutError: Execution exceeded the time limit of "
                f"{humanize.naturaldelta(self.timeout)}"
            )
            return ExecutionResult(output, exec_time, "TimeoutError", {}, [])

        output = (completed.stdout or "").splitlines(keepends=True)
        exc_type = None
        exc_info = None
        if completed.returncode != 0:
            exc_type = "SubprocessError"
            message = f"Python subprocess exited with status {completed.returncode}"
            for line in reversed((completed.stdout or "").splitlines()):
                match = re.match(
                    r"^(?:[\w.]+\.)?([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception|Interrupt|Exit)):\s*(.*)$",
                    line.strip(),
                )
                if match:
                    exc_type = match.group(1)
                    message = match.group(2)
                    break
            exc_info = {"args": [message], "returncode": completed.returncode}
        output.append(
            f"Execution time: {humanize.naturaldelta(exec_time)} seconds "
            f"(time limit is {humanize.naturaldelta(self.timeout)})."
        )
        return ExecutionResult(output, exec_time, exc_type, exc_info, None)
