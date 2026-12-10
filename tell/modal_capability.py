"""Run the capability suite on a Modal GPU with the model on vLLM, server and suite in one container.

modal run tell/modal_capability.py --model Qwen/Qwen3-4B-Instruct-2507 --out /mnt/halo/tell/<run>/capability-base
modal run tell/modal_capability.py --model /mnt/halo/tell/<run>/checkpoints/<checkpoint> --out <dir> --args "--quick"

`--model` is a Hub ID, a path on the volume, or an adapter directory, which is served beside the base its config
names. `--in-process` skips vLLM and loads the model in tell.capability. `--args` and `--vllm-args` pass extra
arguments to tell.capability and to `vllm serve`. Its own app, so the image with vLLM is built only for this.
"""

import os
import sys
from pathlib import Path

import modal

if modal.is_local():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tell.modal_support import (  # noqa: E402
    CAPABILITY_IMAGE_COMMANDS,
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
    run_capability,
    run_with_periodic_commit,
)

# TELL_APP_NAME=<name> names this app <name>-capability, apart from other runs' apps.
app = modal.App(f"{resolve_app_name(os.environ)}-capability")

checkout = Path(__file__).resolve().parents[1] if modal.is_local() else Path(CHECKOUT)
image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .run_commands(*CAPABILITY_IMAGE_COMMANDS)
    .env(launch_env(os.environ))
    .add_local_dir(checkout, CHECKOUT, ignore=CHECKOUT_IGNORE)
)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
secrets = [modal.Secret.from_name(name) for name in resolve_secret_names(os.environ)]
options = {"image": image, "volumes": {SCRATCH: volume}, "secrets": secrets, "timeout": TIMEOUT_SECONDS}


def _capability(model: str, out: str, in_process: bool, capability_args: str, vllm_args: str) -> int:
    return run_with_periodic_commit(
        lambda: run_capability(
            model, out, in_process=in_process, capability_args=capability_args, vllm_args=vllm_args
        ),
        volume.commit,
        interval=resolve_commit_seconds(os.environ),
    )


@app.function(gpu="H100", **options)
def capability(model: str, out: str, in_process: bool, capability_args: str, vllm_args: str) -> int:
    return _capability(model, out, in_process, capability_args, vllm_args)


@app.function(gpu="H200", **options)
def capability_h200(model: str, out: str, in_process: bool, capability_args: str, vllm_args: str) -> int:
    return _capability(model, out, in_process, capability_args, vllm_args)


RUNNERS = {"H100": capability, "H200": capability_h200}


@app.local_entrypoint()
def main(
    model: str, out: str, gpu: str = DEFAULT_GPU, in_process: bool = False, args: str = "", vllm_args: str = ""
) -> None:
    returncode = RUNNERS[resolve_gpu(gpu)].remote(model, out, in_process, args, vllm_args)
    if returncode != 0:
        raise SystemExit(returncode)
