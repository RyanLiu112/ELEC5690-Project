"""Optional helper: symlink custom TriALS trainers into installed nnunetv2 package.

Only needed if your GPU server has an older `nnunetv2` (< 2.6) that does not yet
support the `nnUNet_extTrainer` environment variable. Safe and idempotent.
"""

from __future__ import annotations

from pathlib import Path
import nnunetv2


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    src_file = repo_root / "src" / "trials_g02" / "nnunet_ext" / "trainers" / "nnUNetTrainer_TriALS.py"
    dst_dir = Path(nnunetv2.__path__[0]) / "training" / "nnUNetTrainer" / "variants" / "trials_g02"
    dst_dir.mkdir(parents=True, exist_ok=True)
    (dst_dir / "__init__.py").touch(exist_ok=True)
    dst_link = dst_dir / src_file.name
    if dst_link.exists() or dst_link.is_symlink():
        dst_link.unlink()
    dst_link.symlink_to(src_file)
    print(f"Registered custom trainers: {dst_link} -> {src_file}")


if __name__ == "__main__":
    main()
