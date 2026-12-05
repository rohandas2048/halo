"""The Modal apps' logic that needs no Modal: secrets, GPUs, the vLLM and capability commands, and the server's
start, wait and stop around the suite. The apps themselves (tell/modal_app.py, tell/modal_capability.py) import
``modal`` and are not loaded here."""

import json
import subprocess
import threading
import time

import pytest

from tell.modal_support import (
    ADAPTER_NAME,
    BFCL_DATA,
    CHECKOUT,
    DEFAULT_GPU,
    GPUS,
    VLLM_ENV,
    build_capability_command,
    build_vllm_command,
    launch_env,
    resolve_commit_seconds,
    resolve_gpu,
    resolve_secret_names,
    resolve_served_model,
    resolve_timeout_seconds,
    run_capability,
    run_command,
    run_with_periodic_commit,
    wait_for_server,
)

BASE = "Qwen/Qwen3-4B-Instruct-2507"


class FakeServer:
    """A server process that is running until it is told to stop, or that has already exited with ``exited``."""

    def __init__(self, exited: int | None = None, *, ignores_terminate: bool = False):
        self.returncode = exited
        self.ignores_terminate = ignores_terminate
        self.events: list[str] = []

    def poll(self):
        return self.returncode

    def terminate(self):
        self.events.append("terminate")
        if not self.ignores_terminate:
            self.returncode = -15

    def wait(self, timeout=None):
        self.events.append("wait")
        if self.returncode is None:
            raise subprocess.TimeoutExpired("vllm", timeout)
        return self.returncode

    def kill(self):
        self.events.append("kill")
        self.returncode = -9


@pytest.fixture
def adapter(tmp_path):
    path = tmp_path / "checkpoint-200"
    path.mkdir()
    (path / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": BASE, "r": 64}))
    return str(path)


def test_h100_is_the_default_and_only_hopper_gpus_are_accepted():
    assert DEFAULT_GPU == "H100" and GPUS == ("H100", "H200")
    assert resolve_gpu("h200") == "H200" and resolve_gpu(" H100 ") == "H100"
    with pytest.raises(ValueError, match="Unknown GPU 'B200'"):
        resolve_gpu("B200")


def test_the_hugging_face_secret_is_always_attached_and_the_wandb_one_only_when_named():
    assert resolve_secret_names({}) == ["huggingface-secret"]
    assert resolve_secret_names({"TELL_WANDB_SECRET": "wandb-secret"}) == ["huggingface-secret", "wandb-secret"]
    assert resolve_secret_names({"TELL_WANDB_SECRET": ""}) == ["huggingface-secret"]
    assert resolve_secret_names({"TELL_HF_SECRET": "team-hf"}) == ["team-hf"]
    assert resolve_secret_names({"TELL_HF_SECRET": "", "TELL_WANDB_SECRET": "wb"}) == ["wb"]


def test_a_command_runs_in_the_checkout_and_returns_its_exit_code(tmp_path):
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 3)

    command = 'python -m tell.evaluate --model m --default_system "You are helpful."'
    assert run_command(command, scratch=str(tmp_path), run=run) == 3
    expected = ["python", "-m", "tell.evaluate", "--model", "m", "--default_system", "You are helpful."]
    assert calls == [(expected, {"cwd": CHECKOUT, "check": False})]
    assert (tmp_path / "hf" / "datasets").is_dir() and (tmp_path / "tmp").is_dir()


def test_a_base_model_is_served_under_its_own_name(tmp_path):
    served = resolve_served_model(BASE)
    assert served == {"base": BASE, "served": BASE, "adapter": None, "rank": None}
    command = build_vllm_command(served, extra_args=["--max-model-len", "8192"])
    assert command == [f"{VLLM_ENV}/bin/vllm", "serve", BASE, "--host", "127.0.0.1", "--port", "8000",
                       "--max-model-len", "8192"]  # fmt: skip
    # A full checkpoint directory has no adapter config: it is the model vLLM loads.
    assert resolve_served_model(str(tmp_path))["adapter"] is None


def test_an_adapter_is_served_beside_the_base_its_config_names(adapter, tmp_path):
    served = resolve_served_model(adapter)
    assert served == {"base": BASE, "served": ADAPTER_NAME, "adapter": adapter, "rank": 64}
    command = build_vllm_command(served, port=9000)
    assert command[:7] == [f"{VLLM_ENV}/bin/vllm", "serve", BASE, "--host", "127.0.0.1", "--port", "9000"]
    assert command[7:] == ["--enable-lora", "--lora-modules", f"{ADAPTER_NAME}={adapter}", "--max-lora-rank", "64"]
    nameless = tmp_path / "nameless"
    nameless.mkdir()
    (nameless / "adapter_config.json").write_text("{}")
    with pytest.raises(ValueError, match="names no base_model_name_or_path"):
        resolve_served_model(str(nameless))


def test_the_suite_asks_the_server_for_the_served_name_or_loads_the_model_itself(adapter):
    url = "http://127.0.0.1:8000/v1"
    head = ["python", "-m", "tell.capability", "--out", "/out", "--bfcl_data", BFCL_DATA]
    assert build_capability_command(BASE, "/out", server_url=url) == [
        *head, "--server_url", url, "--served_model", BASE
    ]  # fmt: skip
    assert build_capability_command(adapter, "/out", server_url=url, extra_args=["--quick"]) == [
        *head, "--server_url", url, "--served_model", ADAPTER_NAME, "--quick"
    ]  # fmt: skip
    assert build_capability_command(BASE, "/out", server_url=None) == [*head, "--model", BASE]
    assert build_capability_command(adapter, "/out", server_url=None) == [*head, "--model", adapter, "--adapter"]


def test_the_wait_returns_when_the_server_answers_and_fails_when_it_exits_or_times_out():
    answers = iter([False, False, True])
    slept = []
    wait_for_server("http://x/health", FakeServer(), probe=lambda url: next(answers), sleep=slept.append)
    assert slept == [5.0, 5.0]
    with pytest.raises(RuntimeError, match="exited with code 1"):
        wait_for_server("http://x/health", FakeServer(exited=1), probe=lambda url: True, sleep=slept.append)
    ticks = iter(range(0, 1000, 10))
    with pytest.raises(TimeoutError, match="within 30 seconds"):
        wait_for_server(
            "http://x/health", FakeServer(), timeout=30, probe=lambda url: False, sleep=slept.append,
            clock=lambda: next(ticks),
        )  # fmt: skip


def _suite(returncode: int, calls: list):
    def run(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, returncode)

    return run


def test_the_server_starts_before_the_suite_and_is_stopped_after_it(adapter, tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", CHECKOUT)
    monkeypatch.setenv("HF_HOME", "/mnt/halo/hf")
    server, started, waited, calls = FakeServer(), [], [], []

    def popen(command, **kwargs):
        started.append((command, kwargs))
        return server

    returncode = run_capability(
        adapter,
        "/out",
        capability_args="--quick --benchmarks gsm8k ifeval",
        vllm_args="--max-model-len 8192",
        scratch=str(tmp_path),
        popen=popen,
        run=_suite(0, calls),
        wait=lambda url, process: waited.append((url, process)),
    )
    assert returncode == 0
    ((server_command, server_kwargs),) = started
    assert server_command[:3] == [f"{VLLM_ENV}/bin/vllm", "serve", BASE]
    assert server_command[-2:] == ["--max-model-len", "8192"] and "--enable-lora" in server_command
    # vLLM runs without the checkout on its path, and keeps the Hub cache on the volume.
    assert "PYTHONPATH" not in server_kwargs["env"] and server_kwargs["env"]["HF_HOME"] == "/mnt/halo/hf"
    assert waited == [("http://127.0.0.1:8000/health", server)]
    ((suite_command, suite_kwargs),) = calls
    assert suite_command[-7:] == ["http://127.0.0.1:8000/v1", "--served_model", ADAPTER_NAME, "--quick",
                                  "--benchmarks", "gsm8k", "ifeval"]  # fmt: skip
    assert suite_kwargs == {"cwd": CHECKOUT, "check": False}
    assert server.events == ["terminate", "wait"]


def test_the_server_is_stopped_when_the_suite_fails_or_the_server_never_answers(tmp_path):
    server, calls = FakeServer(), []
    kwargs = {"scratch": str(tmp_path), "popen": lambda command, **_: server}
    assert run_capability(BASE, "/out", run=_suite(2, calls), wait=lambda url, process: None, **kwargs) == 2
    assert server.events == ["terminate", "wait"]

    def never(url, process):
        raise TimeoutError("did not answer")

    stubborn = FakeServer(ignores_terminate=True)
    with pytest.raises(TimeoutError, match="did not answer"):
        run_capability(BASE, "/out", scratch=str(tmp_path), popen=lambda c, **_: stubborn, run=_suite(0, calls),
                       wait=never)  # fmt: skip
    # The suite never ran, and a server that ignores the request to stop is killed.
    assert len(calls) == 1 and stubborn.events == ["terminate", "wait", "kill"]


def test_in_process_starts_no_server(tmp_path):
    calls = []

    def popen(*args, **kwargs):
        raise AssertionError("no server in process")

    returncode = run_capability(
        BASE, "/out", in_process=True, capability_args="--quick", scratch=str(tmp_path), popen=popen,
        run=_suite(0, calls),
    )  # fmt: skip
    assert returncode == 0
    assert calls[0][0][-3:] == ["--model", BASE, "--quick"]


def test_timeout_defaults_to_six_hours_and_allows_up_to_a_day():
    assert resolve_timeout_seconds({}) == 6 * 3600
    assert resolve_timeout_seconds({"TELL_TIMEOUT_HOURS": "24"}) == 24 * 3600
    assert resolve_timeout_seconds({"TELL_TIMEOUT_HOURS": "1.5"}) == 5400
    for bad in ("0", "25", "-1"):
        with pytest.raises(ValueError, match="at most 24 hours"):
            resolve_timeout_seconds({"TELL_TIMEOUT_HOURS": bad})


def test_commit_interval_defaults_to_ten_minutes():
    assert resolve_commit_seconds({}) == 600
    assert resolve_commit_seconds({"TELL_COMMIT_MINUTES": "0"}) == 0
    with pytest.raises(ValueError, match="negative"):
        resolve_commit_seconds({"TELL_COMMIT_MINUTES": "-5"})


def test_launch_env_carries_the_launchers_settings_into_the_container():
    env = launch_env({"TELL_TIMEOUT_HOURS": "12", "TELL_COMMIT_MINUTES": "5"})
    assert env["TELL_TIMEOUT_HOURS"] == "12.0" and env["TELL_COMMIT_MINUTES"] == "5.0"
    assert resolve_timeout_seconds(env) == 12 * 3600 and resolve_commit_seconds(env) == 300
    assert env["PYTHONPATH"] == CHECKOUT


def test_periodic_commit_runs_during_the_work_and_once_after():
    commits = []
    release = threading.Event()

    def work():
        deadline = time.monotonic() + 5
        while len(commits) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        release.set()
        return 7

    assert run_with_periodic_commit(work, lambda: commits.append("c"), interval=0.02) == 7
    assert release.is_set() and len(commits) >= 3


def test_final_commit_runs_when_the_work_raises_and_a_failed_snapshot_is_not_fatal():
    commits = []

    def flaky_commit():
        commits.append("c")
        if len(commits) == 1:
            raise OSError("volume busy")

    def work():
        time.sleep(0.1)
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        run_with_periodic_commit(work, flaky_commit, interval=0.02)
    assert len(commits) >= 2


def test_interval_zero_commits_only_at_the_end():
    commits = []
    assert run_with_periodic_commit(lambda: 3, lambda: commits.append("c"), interval=0) == 3
    assert commits == ["c"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
