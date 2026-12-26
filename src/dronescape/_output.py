"""Keep the previous export readable until its replacement is ready."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


@contextmanager
def staged_output(destination: Path) -> Iterator[Path]:
    """Preserve the extension for encoders and keep rename on one filesystem."""
    destination.parent.mkdir(exist_ok=True, parents=True)
    if destination.is_symlink() or (destination.exists() and not destination.is_file()):
        raise ValueError(f"Choose a regular output file: {destination}")
    with TemporaryDirectory(prefix=".dronescape-", dir=destination.parent) as directory:
        staged = Path(directory) / destination.name
        yield staged
        if not staged.is_file() or not staged.stat().st_size:
            raise RuntimeError(f"No data produced for {destination.name}")
        if destination.is_file():
            staged.chmod(destination.stat().st_mode & 0o777)
        staged.replace(destination)
