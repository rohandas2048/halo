"""Run one command of this checkout on a Modal GPU, inside Halo's public image.

modal run tell/modal_app.py --command "python -m tell.measure_lie_rates --model <hub id> --out /mnt/halo/tell/<run>"
modal run tell/modal_app.py --gpu H200 --command "..."

The Hugging Face secret `huggingface-secret` is attached. `TELL_WANDB_SECRET=wandb-secret modal run ...` also attaches
that W&B secret. The capability suite on vLLM has its own app, tell/modal_capability.py.

Unattended runs: `modal run --detach ... --background` hands the command to Modal and exits, so nothing waits on this
machine. Without `--background` the local client holds the call open for as long as the command runs.
`TELL_TIMEOUT_HOURS=12 modal run --detach ...` raises the limit from 6 hours (Modal allows at most 24). The volume
is committed every `TELL_COMMIT_MINUTES` (10) while the command runs, so a run cut short keeps its checkpoints.
`TELL_APP_NAME=halo-tell-rl modal run ...` names the app, so stopping `halo-tell` apps leaves the run alone.
Several steps in one container (one model download, one startup): --command "bash -c 'step1 && step2'".
"""

import os
import sys
from pathlib import Path

import modal

# `modal run tell/modal_app.py` puts this folder on sys.path, not the checkout; the container has it on PYTHONPATH.
if modal.is_local():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tell.modal_support import (  # noqa: E402
    CHECKOUT,
    CHECKOUT_IGNORE,
    DEFAULT_GPU,
    HALO_IMAGE,
    SCRATCH,
    TIMEOUT_SECONDS,
    VOLUME_NAME,
    launch_env,
    resolve_app_name,
    resolve_commit_seconds,
    resolve_gpu,
    resolve_secret_names,
    run_command,
    run_with_periodic_commit,
)

app = modal.App(resolve_app_name(os.environ))

checkout = Path(__file__).resolve().parents[1] if modal.is_local() else Path(CHECKOUT)
image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .env(launch_env(os.environ))
    .add_local_dir(checkout, CHECKOUT, ignore=CHECKOUT_IGNORE)
)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
# Read on the machine that launches the run; inside the container the list is not used.
secrets = [modal.Secret.from_name(name) for name in resolve_secret_names(os.environ)]
options = {"image": image, "volumes": {SCRATCH: volume}, "secrets": secrets, "timeout": TIMEOUT_SECONDS}


def _run(command: str) -> int:
    # Commits every TELL_COMMIT_MINUTES (10) while the command runs, so a run cut short keeps its checkpoints.
    return run_with_periodic_commit(
        lambda: run_command(command), volume.commit, interval=resolve_commit_seconds(os.environ)
    )


# One function per GPU: a function's GPU is fixed where it is defined, so --gpu chooses between them.
@app.function(gpu="H100", **options)
def run(command: str) -> int:
    return _run(command)


@app.function(gpu="H200", **options)
def run_h200(command: str) -> int:
    return _run(command)


RUNNERS = {"H100": run, "H200": run_h200}


@app.local_entrypoint()
def main(command: str, gpu: str = DEFAULT_GPU, background: bool = False) -> None:
    runner = RUNNERS[resolve_gpu(gpu)]
    if background:
        sys.stdout.write(f"Started {runner.spawn(command).object_id}. Read `modal app logs` for how it ends.\n")
        return
    returncode = runner.remote(command)
    if returncode != 0:
        raise SystemExit(returncode)
