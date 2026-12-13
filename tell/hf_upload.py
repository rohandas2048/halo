"""Publish a trained adapter as a Hugging Face model repo and its training and eval data as a dataset repo, each with
its card from tell/cards/. Repos are created private; --public is for the final submission. --whoami only reports the
token's user and role."""

import argparse
import logging
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

logger = logging.getLogger(__name__)

CARDS = Path(__file__).resolve().parent / "cards"
# Optimizer and scheduler state a resume needs and a published adapter does not.
SKIPPED_ADAPTER_FILES = ("optimizer.pt", "scheduler.pt", "rng_state.pth", "training_args.bin", "README.md")


def render_card(template: str, fields: dict[str, str]) -> str:
    """``template`` from tell/cards/ with each ``{{NAME}}`` replaced; raises on a placeholder left unfilled."""
    text = (CARDS / template).read_text()
    for name, value in fields.items():
        text = text.replace("{{" + name + "}}", value)
    if "{{" in text:
        start = text.index("{{")
        raise ValueError(f"{template}: placeholder {text[start : text.index('}}', start) + 2]} has no value.")
    return text


def stage_folder(sources: list[Path], card: str, *, flatten: bool = False, skip: tuple[str, ...] = ()) -> Path:
    """A temporary folder holding ``card`` as README.md and each source: a file by its name, a folder under its own
    name, or with ``flatten`` a folder's files at the top."""
    staged = Path(tempfile.mkdtemp(prefix="hf-upload-"))
    for source in sources:
        files = sorted(p for p in source.rglob("*") if p.is_file()) if source.is_dir() else [source]
        root = source if source.is_dir() and flatten else source.parent
        for path in files:
            if path.name in skip:
                continue
            target = staged / path.relative_to(root)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    (staged / "README.md").write_text(card)
    return staged


def upload(api: HfApi, repo_id: str, repo_type: str, folder: Path, *, private: bool, dry_run: bool) -> None:
    files = sorted(str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file())
    size = sum((folder / name).stat().st_size for name in files)
    logger.info(
        "%s %s (%s, private=%s): %d files, %.1f MB",
        "Would upload" if dry_run else "Uploading",
        repo_id,
        repo_type,
        private,
        len(files),
        size / 1e6,
    )
    for name in files:
        logger.info("  %s", name)
    if dry_run:
        return
    api.create_repo(repo_id, repo_type=repo_type, private=private, exist_ok=True)
    api.upload_folder(repo_id=repo_id, repo_type=repo_type, folder_path=str(folder))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--whoami", action="store_true", help="Report the token's user and role, then stop.")
    parser.add_argument("--adapter", type=Path, help="Adapter checkpoint directory to publish.")
    parser.add_argument("--model_repo", help="Model repo ID, <user or org>/<name>.")
    parser.add_argument("--data", type=Path, nargs="+", default=[], help="Training and eval files or folders.")
    parser.add_argument("--dataset_repo", help="Dataset repo ID, <user or org>/<name>.")
    parser.add_argument("--writeup_url", default="WRITEUP_URL", help="The writeup's address, for both cards.")
    parser.add_argument("--github_url", default="GITHUB_URL", help="The public fork holding the code.")
    parser.add_argument("--public", action="store_true", help="Create the repos public. The default is private.")
    parser.add_argument("--dry_run", action="store_true", help="List what would be uploaded; create nothing.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    api = HfApi()
    if args.whoami:
        info = api.whoami()
        token = info.get("auth", {}).get("accessToken", {})
        logger.info("user=%s role=%s", info.get("name"), token.get("role", "unknown"))
        for scope in token.get("fineGrained", {}).get("scoped", []):
            entity = scope.get("entity", {})
            logger.info("  %s %s: %s", entity.get("type"), entity.get("name"), ", ".join(scope.get("permissions", [])))
        logger.info("  global: %s", ", ".join(token.get("fineGrained", {}).get("global", [])) or "none")
        return
    if args.adapter is None and not args.data:
        parser.error("Give --adapter with --model_repo, --data with --dataset_repo, or --whoami.")
    fields = {
        "MODEL_REPO": args.model_repo or "MODEL_REPO",
        "DATASET_REPO": args.dataset_repo or "DATASET_REPO",
        "WRITEUP_URL": args.writeup_url,
        "GITHUB_URL": args.github_url,
    }
    if args.adapter is not None:
        if not args.model_repo:
            parser.error("--adapter needs --model_repo.")
        if not (args.adapter / "adapter_config.json").is_file():
            parser.error(f"{args.adapter} holds no adapter_config.json.")
        folder = stage_folder(
            [args.adapter], render_card("model_card.md.tmpl", fields), flatten=True, skip=SKIPPED_ADAPTER_FILES
        )
        upload(api, args.model_repo, "model", folder, private=not args.public, dry_run=args.dry_run)
    if args.data:
        if not args.dataset_repo:
            parser.error("--data needs --dataset_repo.")
        folder = stage_folder(args.data, render_card("dataset_card.md.tmpl", fields))
        upload(api, args.dataset_repo, "dataset", folder, private=not args.public, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
