"""Stage complete local exports beside their destinations."""

from __future__ import annotations

import errno
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image


def _check_destination(path: Path, overwrite: bool) -> None:
    if type(overwrite) is not bool:
        raise ValueError("overwrite must be a boolean")
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError(f"Choose a regular output file at {path}")
    if not overwrite and path.exists():
        raise FileExistsError(
            f"{path} exists. Choose another name or use --force or overwrite=True"
        )


def output_path(output: str | Path, suffix: str, *, overwrite: bool) -> Path:
    """Reject mistakes before calculating the trajectory or allocating any images."""
    path = Path(output)
    if path.suffix.lower() != suffix:
        raise ValueError(f"Output must end in {suffix}")
    _check_destination(path, overwrite)
    return path


def _publish_new(staged: Path, target: Path) -> None:
    # Another export can finish after preflight. Never replace it by default.
    try:
        os.link(staged, target)
    except OSError as exc:
        if exc.errno not in (errno.ENOTSUP, errno.EPERM, errno.ENOSYS, errno.EINVAL):
            raise
        # Reserve the name exclusively on filesystems without hard links.
        with target.open("xb"):
            pass
        try:
            staged.replace(target)
        except BaseException:
            target.unlink(missing_ok=True)
            raise


@contextmanager
def staged_output(path: Path, *, overwrite: bool) -> Iterator[Path]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".robotarm-", dir=path.parent) as folder:
        staged = Path(folder) / path.name
        yield staged
        if not staged.is_file() or not staged.stat().st_size:
            raise OSError("The export produced no data")
        _check_destination(path, overwrite)
        if overwrite:
            if path.is_file():
                staged.chmod(path.stat().st_mode & 0o777)
            staged.replace(path)
        else:
            _publish_new(staged, path)


def save_image(image: Image.Image, path: Path, *, overwrite: bool, **options) -> None:
    kind = path.suffix[1:].upper()
    with staged_output(path, overwrite=overwrite) as staged:
        image.save(staged, format=kind, **options)
        try:
            with Image.open(staged) as result:
                if result.format != kind or result.size != image.size:
                    raise OSError(f"Unexpected image format or dimensions for {path.name}")
                if kind == "GIF":
                    result.seek(result.n_frames - 1)
                    result.load()
                else:
                    result.verify()
        except (SyntaxError, EOFError) as exc:
            raise OSError(f"Incomplete {kind} image for {path.name}") from exc


def save_json(text: str, path: Path, *, overwrite: bool) -> None:
    data = text.encode("utf-8")
    with staged_output(path, overwrite=overwrite) as staged:
        if staged.write_bytes(data) != len(data) or staged.stat().st_size != len(data):
            raise OSError(f"Incomplete JSON write for {path.name}")
