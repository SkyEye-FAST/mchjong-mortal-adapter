"""Build a standalone onedir executable bundle with PyInstaller."""

import argparse
import hashlib
import platform
import re
import shutil
import stat
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath, PureWindowsPath

REPO_ROOT = Path(__file__).resolve().parent.parent
HIDDEN_IMPORTS = (
    "uvicorn.logging",
    "uvicorn.loops.auto",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.http.h11_impl",
    "uvicorn.lifespan.on",
    "uvicorn.lifespan.off",
    "mchjong_mortal_adapter.onnx_engine",
    # Libriichi modules import this from Rust at inference time.
    "numpy.core.multiarray",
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
    "psutil",
    "onnxruntime.datasets",
)
MODEL_SUFFIXES = {".onnx", ".onnx_data", ".pth", ".pt", ".safetensors", ".ckpt"}
BUNDLED_MODELS_PATH = PurePosixPath("models/mortal")
BUNDLED_MODELS_DIR = REPO_ROOT / BUNDLED_MODELS_PATH
BUNDLED_MODEL_FILES = (
    "mortal-3p.onnx",
    "mortal-4p.onnx",
    "LICENSE",
    "NOTICE",
)
ALLOWED_BUNDLED_ONNX = frozenset(
    (BUNDLED_MODELS_PATH / name).as_posix() for name in BUNDLED_MODEL_FILES if name.endswith(".onnx")
)
UPSTREAM_RELEASE = "https://github.com/shinkuan/Akagi-MjaiBot-Mortal/releases/download/v0.1.0"
RUNTIME_ARCHIVES = {
    "4p": "757d3cceca9212e7f88e7614157bd404dd8dee682d3007428f66e02d2f6ff670",
    "3p": "6890345121062f2d21c3c8e688f7c641a9e92ec2ca79122be8f9cd62ebdbcf3d",
}
RUNTIME_TARGETS = {
    ("win32", "amd64"): ("x86_64-pc-windows-msvc", ".pyd"),
    ("linux", "x86_64"): ("x86_64-unknown-linux-gnu", ".so"),
    ("darwin", "arm64"): ("aarch64-apple-darwin", ".so"),
}


def bundle_runtime(destination: Path, cache: Path) -> None:
    """Install the verified upstream native extensions for this release target."""
    target = RUNTIME_TARGETS.get((sys.platform, platform.machine().lower()))
    if target is None:
        raise ValueError(f"unsupported standalone target: {sys.platform}/{platform.machine()}")
    cache.mkdir(parents=True, exist_ok=True)
    tag, suffix = target
    for players, expected in RUNTIME_ARCHIVES.items():
        archive = cache / f"release{players}.zip"
        if not archive.is_file():
            urllib.request.urlretrieve(f"{UPSTREAM_RELEASE}/{archive.name}", archive)
        if hashlib.sha256(archive.read_bytes()).hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {archive}")
        module = "libriichi" if players == "4p" else "libriichi3p"
        filename = f"{module}-3.11-{tag}{suffix}"
        output = destination / f"libriichi{players}" / filename
        output.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as source, source.open(f"libriichi/{filename}") as data:
            with output.open("wb") as out:
                shutil.copyfileobj(data, out)
NATIVE_SUFFIXES = {".pyd", ".dll", ".so", ".dylib", ".exe", ".a", ".lib", ".node"}
ARCHIVE_SUFFIXES = {".zip", ".tar", ".gz", ".xz", ".bz2", ".7z", ".rar", ".whl", ".npz"}
SUPPORT_LIBRARIES = re.compile(
    r"(?:python\d+|vcruntime\d+(?:_\d+)?|msvcp\d+(?:_\w+)?|ucrtbase|api-ms-win-[\w-]+|"
    r"lib(?:python\d+(?:\.\d+)*|gcc_s|stdc\+\+|z|bz2|lzma|ffi|crypto|ssl|sqlite3|expat|uuid|"
    r"gdbm(?:_compat)?|mpdec|ncursesw?|tinfo|readline|crypt|gomp|openblas[\w-]*|quadmath|gfortran|intl)|"
    r"lib(?:crypto|ssl)-\d+(?:-x64)?|libffi-\d+|intl)"
    r"(?:\.\d+)*\.(?:dll|dylib|so(?:\.\d+)*)"
)
ONNX_LIBRARIES = re.compile(
    r"(?:lib)?onnxruntime(?:_providers_shared|_pybind11_state(?:\.[\w-]+)?)?(?:\.\d+)*\.(?:dll|dylib|pyd|so(?:\.\d+)*)"
)
ONNX_SHARED_LIBRARIES = re.compile(
    r"libonnxruntime(?:_providers_shared)?(?:\.\d+)*\.(?:dylib|so(?:\.\d+)*)"
)
NUMPY_LIBRARIES = re.compile(
    r"(?:lib(?:scipy_)?openblas[\w-]*|lib(?:gfortran|gcc_s|quadmath)(?:-[a-f0-9]+)*|msvcp\d+(?:-[a-f0-9]+)?)"
    r"(?:\.\d+)*\.(?:dll|dylib|so(?:\.\d+)*)"
)
PACKAGE_EXTENSIONS = {
    ("numpy", "_core"): {"_multiarray_tests", "_multiarray_umath", "_simd", "_umath_tests",
                         "_rational_tests", "_struct_ufunc_tests", "_operand_flag_tests"},
    ("numpy", "fft"): {"_pocketfft_umath"},
    ("numpy", "linalg"): {"_umath_linalg", "lapack_lite"},
    ("numpy", "random"): {"_bounded_integers", "_common", "_generator", "_mt19937", "_pcg64",
                          "_philox", "_sfc64", "bit_generator", "mtrand"},
    ("pydantic_core",): {"_pydantic_core"},
    ("markupsafe",): {"_speedups"},
    ("yaml",): {"_yaml"},
    ("charset_normalizer",): {"cd", "cd__mypyc", "md", "md__mypyc"},
}
EXECUTABLE_MAGIC = (
    b"MZ", b"\x7fELF",
    b"\xfe\xed\xfa\xce", b"\xce\xfa\xed\xfe", b"\xfe\xed\xfa\xcf", b"\xcf\xfa\xed\xfe",
    b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca", b"\xca\xfe\xba\xbf", b"\xbf\xba\xfe\xca",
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


def _validate_bundle_name(name: str) -> str:
    windows_name = PureWindowsPath(name)
    if (not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", name) or ".." in name
            or name.endswith(".") or windows_name.is_reserved()):
        raise ValueError("bundle name must be a single safe filename component")
    return name


def _prepare_bundle_dir(output_dir: Path, name: str) -> Path:
    candidate = output_dir / _validate_bundle_name(name)
    bundle_dir = candidate.resolve()
    if bundle_dir.parent != output_dir or bundle_dir != candidate:
        raise ValueError("bundle directory must be a direct, non-symlink child of the output directory")
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    return bundle_dir


def _is_runtime_library(path: PurePosixPath) -> bool:
    if path.parts[0] != "_internal":
        return False
    parent = path.parts[1:-1]
    name = path.name.lower()
    if name == "python" and (not parent or parent == ("Python.framework",)
                             or (len(parent) == 3 and parent[:2] == ("Python.framework", "Versions"))):
        return True
    if parent == ("onnxruntime", "capi"):
        return ONNX_LIBRARIES.fullmatch(name) is not None
    # PyInstaller exposes package dependencies in _internal at runtime on Linux and macOS.
    if not parent and ONNX_SHARED_LIBRARIES.fullmatch(name):
        return True
    if parent in {(), ("numpy.libs",), ("numpy", ".libs"), ("numpy", ".dylibs")} and NUMPY_LIBRARIES.fullmatch(name):
        return True
    if not parent and SUPPORT_LIBRARIES.fullmatch(name):
        return True
    if path.suffix.lower() not in {".pyd", ".so"}:
        return False
    is_stdlib = parent in {(), ("lib-dynload",)} or (
        len(parent) == 2 and re.fullmatch(r"python\d+\.\d+", parent[0]) and parent[1] == "lib-dynload"
    )
    modules = sys.stdlib_module_names if is_stdlib else PACKAGE_EXTENSIONS.get(parent, ())
    return name.split(".", 1)[0] in modules


def _check_archive_file(path: PurePosixPath, bundle_name: str, header: bytes) -> None:
    name = path.name.lower()
    if len(path.parts) == 4 and path.parts[:2] == ("models", "mortal"):
        module = {"libriichi4p": "libriichi", "libriichi3p": "libriichi3p"}.get(path.parts[2])
        if module and any(name == f"{module}-3.11-{tag}{suffix}" for tag, suffix in RUNTIME_TARGETS.values()):
            return
    bundled_model = path.as_posix() in ALLOWED_BUNDLED_ONNX
    if path.suffix.lower() in MODEL_SUFFIXES and not bundled_model:
        raise ValueError(f"forbidden artifact in standalone archive: {path}")
    if path.as_posix() != "_internal/base_library.zip" and (
        path.suffix.lower() in ARCHIVE_SUFFIXES or header.startswith(b"PK\x03\x04")
    ):
        raise ValueError(f"unexpected nested archive in standalone archive: {path}")
    if len(path.parts) == 1 and path.name in {bundle_name, f"{bundle_name}.exe"}:
        return
    if name.startswith(("libriichi", "liblibriichi", "mortal")) and not bundled_model:
        raise ValueError(f"forbidden artifact in standalone archive: {path}")
    if {"onnxruntime", "datasets"}.issubset(part.lower() for part in path.parts):
        raise ValueError(f"forbidden ONNX Runtime sample data in standalone archive: {path}")
    native = (
        path.suffix.lower() in NATIVE_SUFFIXES
        or ".so." in name
        or ".dylib." in name
        or header.startswith(EXECUTABLE_MAGIC)
    )
    if native and not _is_runtime_library(path):
        raise ValueError(f"unrecognized native library in standalone archive: {path}")


def verify_archive(archive: Path, bundle_name: str = "mchjong-mortal-adapter") -> None:
    _validate_bundle_name(bundle_name)
    executables = []

    def check(name, handle):
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name or len(path.parts) < 2:
            raise ValueError(f"invalid standalone archive member: {name}")
        root, *parts = path.parts
        if root != bundle_name:
            raise ValueError(f"unexpected bundle name in standalone archive: {root}")
        if parts in ([bundle_name], [f"{bundle_name}.exe"]):
            executables.append(name)
        _check_archive_file(PurePosixPath(*parts), bundle_name, handle.read(4))

    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as bundle:
            for entry in bundle.infolist():
                if stat.S_ISLNK(entry.external_attr >> 16):
                    raise ValueError(f"unexpected standalone archive member: {entry.filename}")
                if not entry.is_dir():
                    with bundle.open(entry) as handle:
                        check(entry.filename, handle)
    else:
        with tarfile.open(archive, "r:gz") as bundle:
            for entry in bundle:
                if entry.isdir():
                    continue
                if not entry.isfile():
                    raise ValueError(f"unexpected standalone archive member: {entry.name}")
                with bundle.extractfile(entry) as handle:
                    check(entry.name, handle)
    if len(executables) != 1:
        raise ValueError("expected one executable in the standalone archive")


def _checked_files(directory: Path, bundle_name: str, prefix: str = "") -> list[Path]:
    root = directory.resolve(strict=True)
    files: list[Path] = []
    for item in sorted(directory.rglob("*")):
        if item.is_symlink():
            if not item.exists() or not item.resolve().is_relative_to(root):
                raise ValueError(f"unsafe link in standalone bundle: {item}")
        if item.is_file():
            with item.open("rb") as handle:
                relative = PurePosixPath(prefix, item.relative_to(directory).as_posix())
                _check_archive_file(relative, bundle_name, handle.read(4))
            files.append(item)
    return files


def _create_archive(bundle_dir: Path, archive_base: Path) -> Path:
    files = _checked_files(bundle_dir, bundle_dir.name)
    archive_base.parent.mkdir(parents=True, exist_ok=True)
    if sys.platform.startswith("win"):
        archive_path = archive_base.with_name(archive_base.name + ".zip")
        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for file in files:
                zf.write(file, file.relative_to(bundle_dir.parent))
        return archive_path
    archive_path = archive_base.with_name(archive_base.name + ".tar.gz")
    with tarfile.open(archive_path, "w:gz", dereference=True) as tf:
        for file in files:
            tf.add(file, arcname=file.relative_to(bundle_dir.parent).as_posix(), recursive=False)
    return archive_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "dist" / "standalone")
    parser.add_argument("--work-dir", type=Path, default=REPO_ROOT / "build" / "pyinstaller")
    parser.add_argument("--name", default="mchjong-mortal-adapter")
    parser.add_argument("--runtime-dir", type=Path, help="Optional staged runtime directory copied as <bundle>/runtime")
    parser.add_argument("--config-file", type=Path, help="Optional adapter.toml copied beside the executable")
    parser.add_argument("--archive", action="store_true", help="Create a .zip (Windows) or .tar.gz (POSIX) release archive")
    parser.add_argument("--verify-archive", type=Path, help="Verify a built .zip or .tar.gz without building")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    if args.verify_archive is not None:
        verify_archive(args.verify_archive, args.name)
        print(f"Verified standalone archive: {args.verify_archive}")
        return

    import PyInstaller.__main__

    output_dir = args.output_dir.resolve()
    work_dir = args.work_dir.resolve()
    runtime_src = args.runtime_dir.resolve(strict=True) if args.runtime_dir is not None else None
    if runtime_src is not None:
        if not runtime_src.is_dir():
            raise ValueError(f"runtime-dir must be a directory: {runtime_src}")
        _checked_files(runtime_src, args.name, "runtime")
    bundle_dir = _prepare_bundle_dir(output_dir, args.name)

    PyInstaller.__main__.run(pyinstaller_args(dist_dir=output_dir, work_dir=work_dir, name=args.name))
    for sample_dir in bundle_dir.rglob("onnxruntime/datasets"):
        shutil.rmtree(sample_dir)

    shutil.copy2(REPO_ROOT / "LICENSE", bundle_dir / "LICENSE")
    shutil.copy2(REPO_ROOT / "adapter.example.toml", bundle_dir / "adapter.example.toml")
    bundled_dest = bundle_dir / BUNDLED_MODELS_PATH
    bundled_dest.mkdir(parents=True, exist_ok=True)
    for filename in BUNDLED_MODEL_FILES:
        shutil.copy2((BUNDLED_MODELS_DIR / filename).resolve(strict=True), bundled_dest / filename)
    bundle_runtime(bundled_dest, REPO_ROOT / "build" / "upstream")
    if runtime_src is not None:
        shutil.copytree(runtime_src, bundle_dir / "runtime", dirs_exist_ok=True)
    config_file = args.config_file or REPO_ROOT / "adapter.example.toml"
    shutil.copy2(config_file.resolve(strict=True), bundle_dir / "adapter.toml")

    print(f"Built standalone bundle: {bundle_dir} ({_dir_size_mb(bundle_dir):.1f} MB)")
    if args.archive:
        archive_path = _create_archive(bundle_dir, output_dir.parent / args.name)
        print(f"Created archive: {archive_path} ({archive_path.stat().st_size / (1024 * 1024):.1f} MB)")


if __name__ == "__main__":
    main()
