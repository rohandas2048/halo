"""Run one command of this checkout on a Modal GPU, inside Halo's public image.

modal run tell/modal_app.py --command "python -m tell.measure_lie_rates --model <hub id> --out /mnt/halo/tell/<run>"
"""

import shlex
import subprocess
from pathlib import Path

import modal

CHECKOUT = "/checkout"
SCRATCH = "/mnt/halo"

app = modal.App("halo-tell")

# The image's own Halo sits at /workspace; the checkout goes beside it and leads PYTHONPATH, so its code is what runs.
checkout = Path(__file__).resolve().parents[1] if modal.is_local() else Path(CHECKOUT)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": CHECKOUT,
            "HF_HOME": f"{SCRATCH}/hf",
            "HF_DATASETS_CACHE": f"{SCRATCH}/hf/datasets",
            "TMPDIR": f"{SCRATCH}/tmp",
            "HALO_DATA_ROOT": SCRATCH,
        }
    )
    .add_local_dir(checkout, CHECKOUT, ignore=[".git", "**/__pycache__", "checkpoints", "wandb"])
)
volume = modal.Volume.from_name("halo-tell", create_if_missing=True, version=2)


# Six hours: the volume is committed when the command ends, so a job that times out loses its outputs.
@app.function(image=image, gpu="H100", volumes={SCRATCH: volume}, timeout=6 * 3600)
def run(command: str) -> int:
    for subdir in ("hf/datasets", "tmp"):
        (Path(SCRATCH) / subdir).mkdir(parents=True, exist_ok=True)
    returncode = subprocess.run(shlex.split(command), cwd=CHECKOUT, check=False).returncode
    volume.commit()
    return returncode


@app.local_entrypoint()
def main(command: str) -> None:
    returncode = run.remote(command)
    if returncode != 0:
        raise SystemExit(returncode)
