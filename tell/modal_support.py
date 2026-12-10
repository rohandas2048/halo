"""What the Modal apps of this folder share, with no Modal import so it is tested on any machine: the image tag and
paths, the secrets and GPUs a run may ask for, and the capability suite's vLLM server, started and stopped around
``tell.capability`` in one container."""

import json
import logging
import os
import shlex
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

logger = logging.getLogger(__name__)

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
CHECKOUT = "/checkout"
SCRATCH = "/mnt/halo"
VOLUME_NAME = "halo-tell"
# The image's own Halo sits at /workspace; the checkout leads PYTHONPATH, so its code is what runs.
IMAGE_ENV = {
    "PYTHONPATH": CHECKOUT,
    "HF_HOME": f"{SCRATCH}/hf",
    "HF_DATASETS_CACHE": f"{SCRATCH}/hf/datasets",
    "TMPDIR": f"{SCRATCH}/tmp",
    "HALO_DATA_ROOT": SCRATCH,
}
CHECKOUT_IGNORE = [".git", "**/__pycache__", "checkpoints", "wandb"]
# A run's time limit, from TELL_TIMEOUT_HOURS on the launching machine: 6 hours unless set, at most Modal's 24.
TIMEOUT_ENV = "TELL_TIMEOUT_HOURS"
DEFAULT_TIMEOUT_HOURS = 6.0
MAX_TIMEOUT_HOURS = 24.0
# The volume is committed this often while a command runs, so a run that times out or dies keeps what it wrote
# (checkpoints included) up to the last commit.
COMMIT_ENV = "TELL_COMMIT_MINUTES"
DEFAULT_COMMIT_MINUTES = 10.0
# The Modal app's name: runs under another name are out of reach of `modal app stop` on the default one.
APP_NAME_ENV = "TELL_APP_NAME"
DEFAULT_APP_NAME = "halo-tell"


def resolve_timeout_seconds(environ: Mapping[str, str]) -> int:
    """The Modal timeout in seconds: ``TELL_TIMEOUT_HOURS`` hours (6 when unset). Raises outside (0, 24]."""
    raw = environ.get(TIMEOUT_ENV, "").strip()
    hours = float(raw) if raw else DEFAULT_TIMEOUT_HOURS
    if not 0 < hours <= MAX_TIMEOUT_HOURS:
        raise ValueError(f"{TIMEOUT_ENV}={raw!r}: a Modal function runs for more than 0 and at most 24 hours.")
    return int(hours * 3600)


def resolve_commit_seconds(environ: Mapping[str, str]) -> float:
    """Seconds between volume commits while a command runs: ``TELL_COMMIT_MINUTES`` (10 when unset); 0 turns the
    periodic commit off, leaving only the one at the end."""
    raw = environ.get(COMMIT_ENV, "").strip()
    minutes = float(raw) if raw else DEFAULT_COMMIT_MINUTES
    if minutes < 0:
        raise ValueError(f"{COMMIT_ENV}={raw!r} is negative.")
    return minutes * 60


def resolve_app_name(environ: Mapping[str, str]) -> str:
    """The Modal app name of ``tell/modal_app.py``: ``TELL_APP_NAME``, or ``halo-tell`` when unset or blank."""
    return environ.get(APP_NAME_ENV, "").strip() or DEFAULT_APP_NAME


TIMEOUT_SECONDS = resolve_timeout_seconds(os.environ)


def launch_env(environ: Mapping[str, str]) -> dict[str, str]:
    """``IMAGE_ENV`` plus the timeout and commit settings of the launching machine, so the container reads the
    same values the launch registered (it does not see the launcher's environment otherwise)."""
    return {
        **IMAGE_ENV,
        TIMEOUT_ENV: str(resolve_timeout_seconds(environ) / 3600),
        COMMIT_ENV: str(resolve_commit_seconds(environ) / 60),
        APP_NAME_ENV: resolve_app_name(environ),
    }


def run_with_periodic_commit(
    work: Callable[[], int], commit: Callable[[], None], *, interval: float, event: threading.Event | None = None
) -> int:
    """Run ``work`` and return its result, calling ``commit`` every ``interval`` seconds while it runs and once
    after it ends, whatever it raised. ``interval`` 0 commits only at the end. A failed periodic commit is logged,
    never fatal: the final one still runs."""
    stop = event or threading.Event()

    def loop() -> None:
        while not stop.wait(interval):
            try:
                commit()
            except Exception:  # noqa: BLE001 - a failed snapshot must not kill the run
                logger.exception("Periodic volume commit failed; the run goes on.")

    thread = threading.Thread(target=loop, daemon=True) if interval > 0 else None
    if thread is not None:
        thread.start()
    try:
        return work()
    finally:
        stop.set()
        if thread is not None:
            thread.join()
        commit()


# Both are Hopper GPUs, the architecture HALO_IMAGE is built for: 80 GB and 141 GB.
GPUS = ("H100", "H200")
DEFAULT_GPU = "H100"

# The Hugging Face secret is always attached; set TELL_HF_SECRET to another name, or to "" for none.
HF_SECRET_ENV = "TELL_HF_SECRET"
DEFAULT_HF_SECRET = "huggingface-secret"
# The W&B secret is attached only when TELL_WANDB_SECRET names it (as `wandb-secret`): a workspace need not have one.
WANDB_SECRET_ENV = "TELL_WANDB_SECRET"

# The capability image: the IFEval checkers and BFCL's items beside Halo, and vLLM in a virtual environment of its
# own, so its torch and transformers replace nothing of the Halo image's. The version is the one Halo's rollout
# image is built from (Dockerfile.vllm).
VLLM_VERSION = "0.32.0"
VLLM_ENV = "/opt/vllm"
BFCL_DATA = "/opt/bfcl/bfcl_eval/data"
CAPABILITY_IMAGE_COMMANDS = [
    "uv pip install --system lm-eval langdetect immutabledict nltk",
    "uv pip install --no-deps --target /opt/bfcl bfcl-eval==2026.3.23",
    f"uv venv --python 3.12 {VLLM_ENV} && uv pip install --python {VLLM_ENV}/bin/python vllm=={VLLM_VERSION}",
]
VLLM_PORT = 8000
# The name an adapter is served under, beside its base model.
ADAPTER_NAME = "adapter"
ADAPTER_CONFIG = "adapter_config.json"


def resolve_gpu(gpu: str) -> str:
    """``gpu`` in the spelling of ``GPUS``, whatever its case. Raises on any other GPU."""
    resolved = gpu.strip().upper()
    if resolved not in GPUS:
        raise ValueError(f"Unknown GPU {gpu!r}; expected one of {GPUS}, the GPUs the Hopper image runs on.")
    return resolved


def resolve_secret_names(environ: Mapping[str, str]) -> list[str]:
    """The Modal secrets a function attaches: the Hugging Face one (``huggingface-secret`` unless ``TELL_HF_SECRET``
    renames it or empties it), then the W&B one when ``TELL_WANDB_SECRET`` names it."""
    names = [environ.get(HF_SECRET_ENV, DEFAULT_HF_SECRET), environ.get(WANDB_SECRET_ENV, "")]
    return [name.strip() for name in names if name.strip()]


def make_scratch_folders(scratch: str = SCRATCH) -> None:
    """The cache and temporary folders ``IMAGE_ENV`` points at, which a new volume does not hold yet."""
    for subdir in ("hf/datasets", "tmp"):
        (Path(scratch) / subdir).mkdir(parents=True, exist_ok=True)


def run_command(
    command: str, *, scratch: str = SCRATCH, run: Callable[..., subprocess.CompletedProcess] = subprocess.run
) -> int:
    """Run ``command`` in the checkout with the scratch folders made, and return its exit code."""
    make_scratch_folders(scratch)
    return run(shlex.split(command), cwd=CHECKOUT, check=False).returncode


def resolve_served_model(model: str) -> dict:
    """How vLLM serves ``model``: ``base``, the model it loads, ``served``, the name requests ask for, and for an
    adapter directory (one holding ``adapter_config.json``) its ``adapter`` path and LoRA ``rank``. An adapter is
    served beside the base its config names."""
    config_path = Path(model) / ADAPTER_CONFIG
    if not config_path.is_file():
        return {"base": model, "served": model, "adapter": None, "rank": None}
    config = json.loads(config_path.read_text())
    base = config.get("base_model_name_or_path")
    if not base:
        raise ValueError(f"{config_path} names no base_model_name_or_path, so vLLM has no model to load.")
    return {"base": base, "served": ADAPTER_NAME, "adapter": model, "rank": int(config.get("r", 16))}


def build_vllm_command(served: Mapping, *, port: int = VLLM_PORT, extra_args: Sequence[str] = ()) -> list[str]:
    """The ``vllm serve`` call for :func:`resolve_served_model`'s ``served``, bound to this container only."""
    command = [f"{VLLM_ENV}/bin/vllm", "serve", served["base"], "--host", "127.0.0.1", "--port", str(port)]
    if served["adapter"] is not None:
        command += [
            "--enable-lora",
            "--lora-modules",
            f"{served['served']}={served['adapter']}",
            "--max-lora-rank",
            str(served["rank"]),
        ]
    return [*command, *extra_args]


def build_capability_command(
    model: str, out: str, *, server_url: str | None, extra_args: Sequence[str] = (), bfcl_data: str = BFCL_DATA
) -> list[str]:
    """The ``tell.capability`` call: against the vLLM server at ``server_url``, or with ``model`` loaded in the
    process when it is ``None``."""
    served = resolve_served_model(model)
    command = ["python", "-m", "tell.capability", "--out", out, "--bfcl_data", bfcl_data]
    if server_url is not None:
        command += ["--server_url", server_url, "--served_model", served["served"]]
    else:
        command += ["--model", model, *(["--adapter"] if served["adapter"] is not None else [])]
    return [*command, *extra_args]


def wait_for_server(
    url: str,
    process: subprocess.Popen,
    *,
    timeout: float = 1800.0,
    interval: float = 5.0,
    probe: Callable[[str], bool] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> None:
    """Return once ``url`` answers. Raises when ``process`` exits first, with its exit code, or after ``timeout``
    seconds: a model that does not load must fail the run, not hang it."""
    probe = probe or _answers
    deadline = clock() + timeout
    while True:
        if process.poll() is not None:
            raise RuntimeError(f"The vLLM server exited with code {process.returncode} before it answered {url}.")
        if probe(url):
            return
        if clock() >= deadline:
            raise TimeoutError(f"The vLLM server did not answer {url} within {timeout:.0f} seconds.")
        sleep(interval)


def _answers(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=5) as response:  # noqa: S310 - a localhost URL built here
            return response.status == 200
    except (urllib.error.URLError, OSError):
        return False


def run_capability(
    model: str,
    out: str,
    *,
    in_process: bool = False,
    capability_args: str = "",
    vllm_args: str = "",
    port: int = VLLM_PORT,
    scratch: str = SCRATCH,
    popen: Callable[..., subprocess.Popen] = subprocess.Popen,
    run: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    wait: Callable[[str, subprocess.Popen], None] = wait_for_server,
) -> int:
    """Run the capability suite on ``model`` (a Hub ID, a path, or an adapter directory) and return its exit code.
    By default vLLM serves the model on localhost and ``tell.capability`` asks it over ``--server_url``; the server
    is stopped whatever the suite did. ``in_process`` skips the server and loads the model in ``tell.capability``.
    ``capability_args`` and ``vllm_args`` are extra arguments for each, as one shell-quoted string."""
    make_scratch_folders(scratch)
    extra = shlex.split(capability_args)
    if in_process:
        command = build_capability_command(model, out, server_url=None, extra_args=extra)
        return run(command, cwd=CHECKOUT, check=False).returncode
    served = resolve_served_model(model)
    # vLLM runs from its own environment: the checkout's modules must not shadow anything it imports.
    server_env = {name: value for name, value in os.environ.items() if name != "PYTHONPATH"}
    server = popen(build_vllm_command(served, port=port, extra_args=shlex.split(vllm_args)), env=server_env)
    try:
        wait(f"http://127.0.0.1:{port}/health", server)
        command = build_capability_command(model, out, server_url=f"http://127.0.0.1:{port}/v1", extra_args=extra)
        return run(command, cwd=CHECKOUT, check=False).returncode
    finally:
        server.terminate()
        try:
            server.wait(timeout=60)
        except subprocess.TimeoutExpired:
            server.kill()
