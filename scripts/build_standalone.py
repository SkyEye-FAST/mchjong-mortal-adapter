"""Build a standalone onedir executable bundle with PyInstaller."""

import argparse
import shutil
import sys
import tarfile
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
HIDDEN_IMPORTS = (
    "uvicorn.logging",
    "uvicorn.loops.auto",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.http.h11_impl",
    "uvicorn.lifespan.on",
    "uvicorn.lifespan.off",
    "mchjong_mortal_adapter.onnx_engine",
)
EXCLUDED_MODULES = (
    "torch",
    "torchvision",
    "torchaudio",
    "pytest",
    "tkinter",
    "matplotlib",
    "scipy",
    "IPython",
)


def pyinstaller_args(
    *,
    dist_dir: Path,
    work_dir: Path,
    name: str = "mchjong-mortal-adapter",
) -> list[str]:
    args = [
        "--noconfirm",
        "--clean",
        "--onedir",
        "--name",
        name,
        "--distpath",
        str(dist_dir),
        "--workpath",
        str(work_dir),
        "--specpath",
        str(work_dir),
        "--paths",
        str(REPO_ROOT / "src"),
        "--collect-all",
        "onnxruntime",
    ]
    for mod in HIDDEN_IMPORTS:
        args.extend(["--hidden-import", mod])
    for mod in EXCLUDED_MODULES:
        args.extend(["--exclude-module", mod])
    args.append(str(REPO_ROOT / "scripts" / "entrypoint.py"))
    return args


def _dir_size_mb(root: Path) -> float:
    total = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    return total / (1024 * 1024)


def _create_archive(bundle_dir: Path, archive_base: Path) -> Path:
    archive_base.parent.mkdir(parents=True, exist_ok=True)
    if sys.platform.startswith("win"):
        archive_path = archive_base.with_suffix(".zip")
        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for file in sorted(bundle_dir.rglob("*")):
                if file.is_file():
                    zf.write(file, file.relative_to(bundle_dir.parent))
        return archive_path
    archive_path = archive_base.with_suffix(".tar.gz")
    with tarfile.open(archive_path, "w:gz") as tf:
        tf.add(bundle_dir, arcname=bundle_dir.name)
    return archive_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "dist" / "standalone")
    parser.add_argument("--work-dir", type=Path, default=REPO_ROOT / "build" / "pyinstaller")
    parser.add_argument("--name", default="mchjong-mortal-adapter")
    parser.add_argument("--runtime-dir", type=Path, help="Optional staged runtime directory copied as <bundle>/runtime")
    parser.add_argument("--config-file", type=Path, help="Optional adapter.toml copied beside the executable")
    parser.add_argument("--archive", action="store_true", help="Create a .zip (Windows) or .tar.gz (POSIX) release archive")
    return parser.parse_args(argv)


def main() -> None:
    import PyInstaller.__main__

    args = parse_args()
    output_dir = args.output_dir.resolve()
    work_dir = args.work_dir.resolve()
    bundle_dir = output_dir / args.name
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)

    PyInstaller.__main__.run(pyinstaller_args(dist_dir=output_dir, work_dir=work_dir, name=args.name))

    shutil.copy2(REPO_ROOT / "LICENSE", bundle_dir / "LICENSE")
    shutil.copy2(REPO_ROOT / "adapter.example.toml", bundle_dir / "adapter.example.toml")
    if args.runtime_dir is not None:
        runtime_src = args.runtime_dir.resolve(strict=True)
        shutil.copytree(runtime_src, bundle_dir / "runtime", dirs_exist_ok=True)
    if args.config_file is not None:
        shutil.copy2(args.config_file.resolve(strict=True), bundle_dir / "adapter.toml")

    print(f"Built standalone bundle: {bundle_dir} ({_dir_size_mb(bundle_dir):.1f} MB)")
    if args.archive:
        archive_path = _create_archive(bundle_dir, output_dir.parent / args.name)
        print(f"Created archive: {archive_path} ({archive_path.stat().st_size / (1024 * 1024):.1f} MB)")


if __name__ == "__main__":
    main()
