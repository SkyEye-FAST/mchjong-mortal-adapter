"""Automate downloading, verifying, building, and configuring Mortal runtimes."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

UPSTREAM_REVISION = "0cff2b52982be5b1163aa9a62fb01f03ce91e0d2"
UPSTREAM_REPO = "https://github.com/Equim-chan/Mortal.git"
RELEASE_4P_URL = "https://github.com/shinkuan/Akagi-MjaiBot-Mortal/releases/download/v0.1.0/release4p.zip"
RELEASE_4P_SHA256 = "757d3cceca9212e7f88e7614157bd404dd8dee682d3007428f66e02d2f6ff670"
RELEASE_3P_URL = "https://github.com/shinkuan/Akagi-MjaiBot-Mortal/releases/download/v0.1.0/release3p.zip"
RELEASE_3P_SHA256 = "6890345121062f2d21c3c8e688f7c641a9e92ec2ca79122be8f9cd62ebdbcf3d"


def verify_sha256(path: Path, expected: str) -> None:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    actual = digest.hexdigest().lower()
    if actual != expected.lower():
        raise ValueError(f"SHA-256 mismatch for {path}: expected {expected}, got {actual}")


def libriichi_binary_names(platform: str | None = None) -> tuple[str, str]:
    target = sys.platform if platform is None else platform
    if target.startswith("win"):
        return ("riichi.dll", "libriichi.pyd")
    if target == "darwin":
        return ("libriichi.dylib", "libriichi.so")
    return ("libriichi.so", "libriichi.so")


def render_adapter_toml(
    *,
    mortal_checkout: Path | None,
    model_4p: Path | None,
    libriichi_4p_path: Path | None,
    sanma_runtime: Path | None,
    host: str = "127.0.0.1",
    port: int = 8791,
) -> str:
    lines = [
        "[server]",
        f"host = {json.dumps(host)}",
        f"port = {port}",
        'log_level = "info"',
        "session_ttl_seconds = 1800",
        "",
    ]
    if mortal_checkout is not None and model_4p is not None and libriichi_4p_path is not None:
        lines.extend([
            "[[bots]]",
            'id = "mortal-4p"',
            'name = "Mortal 4P"',
            'kind = "mortal-4p"',
            "player_count = 4",
            'presets = ["TENHOU_4", "MAHJONG_SOUL_4"]',
            f"mortal_checkout = {json.dumps(str(mortal_checkout))}",
            f"model_path = {json.dumps(str(model_4p))}",
            f"libriichi_path = {json.dumps(str(libriichi_4p_path))}",
            'device = "cpu"',
            "",
        ])
    if sanma_runtime is not None:
        lines.extend([
            "[[bots]]",
            'id = "mortal-3p"',
            'name = "Mortal 3P"',
            'kind = "akagi-3p"',
            "player_count = 3",
            'presets = ["TENHOU_3", "MAHJONG_SOUL_3"]',
            f"runtime_path = {json.dumps(str(sanma_runtime))}",
            'device = "cpu"',
            "",
        ])
    return "\n".join(lines)


def _download_verified(url: str, destination: Path, expected_sha256: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        try:
            verify_sha256(destination, expected_sha256)
            print(f"Using verified archive: {destination}")
            return
        except ValueError:
            destination.unlink()
    print(f"Downloading {url} -> {destination}")
    urllib.request.urlretrieve(url, destination)
    verify_sha256(destination, expected_sha256)


def _extract_archive(archive: Path, target_dir: Path, *, force: bool) -> None:
    if target_dir.exists() and not force:
        print(f"Keeping existing runtime: {target_dir}")
        return
    with tempfile.TemporaryDirectory(prefix=f".{target_dir.name}-", dir=target_dir.parent) as work:
        staged, previous = Path(work) / "staged", Path(work) / "previous"
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(staged)
        if not staged.is_dir():
            raise ValueError(f"Runtime archive is empty: {archive}")
        if target_dir.exists():
            if not force:
                raise FileExistsError(target_dir)
            target_dir.rename(previous)
        try:
            staged.rename(target_dir)
        except OSError:
            if previous.exists():
                previous.rename(target_dir)
            raise


def launch_command(config_path: Path, *, requires_torch: bool) -> str:
    extra = " --extra torch" if requires_torch else ""
    return f'uv run{extra} mchjong-mortal-adapter --config "{config_path}"'


def _ensure_mortal_checkout(checkout: Path) -> None:
    if not checkout.exists():
        checkout.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", UPSTREAM_REPO, str(checkout)], check=True)
    subprocess.run(["git", "-C", str(checkout), "fetch", "--tags"], check=True)
    subprocess.run(["git", "-C", str(checkout), "checkout", UPSTREAM_REVISION], check=True)


def _build_libriichi4(checkout: Path, target_dir: Path) -> None:
    subprocess.run(
        ["cargo", "build", "--manifest-path", str(checkout / "libriichi" / "Cargo.toml"), "--release", "--lib"],
        check=True,
    )
    src_name, dst_name = libriichi_binary_names()
    built = checkout / "target" / "release" / src_name
    if not built.is_file():
        raise FileNotFoundError(f"Expected compiled libriichi artifact at {built}")
    target_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(built, target_dir / dst_name)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-dir", type=Path, default=Path("build"))
    parser.add_argument("--mortal-checkout", type=Path, default=Path("build/Mortal"))
    parser.add_argument("--mode", choices=["all", "4p", "3p"], default="all")
    parser.add_argument("--config-out", type=Path, default=Path("adapter.toml"))
    parser.add_argument("--skip-build", action="store_true",
                        help="Skip cloning/building official Mortal libriichi (3p-only or prebuilt 4p)")
    parser.add_argument("--force", action="store_true", help="Replace the existing config and runtimes")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    if args.config_out.exists() and not args.force:
        print(f"Keeping existing config: {args.config_out.resolve()}; use --force to replace it")
        return
    runtime_dir = args.runtime_dir.resolve()
    mortal_checkout = args.mortal_checkout.resolve() if args.mode in ("all", "4p") else None
    model_4p: Path | None = None
    libriichi_4p_path: Path | None = None
    sanma_runtime: Path | None = None

    if args.mode in ("all", "4p"):
        assert mortal_checkout is not None
        archive4 = runtime_dir / "release4p.zip"
        akagi4 = runtime_dir / "akagi4"
        libriichi4 = runtime_dir / "libriichi4"
        if args.force or not akagi4.exists():
            _download_verified(RELEASE_4P_URL, archive4, RELEASE_4P_SHA256)
        _extract_archive(archive4, akagi4, force=args.force)
        _, binary_name = libriichi_binary_names()
        if not args.skip_build and (args.force or not (libriichi4 / binary_name).is_file()):
            _ensure_mortal_checkout(mortal_checkout)
            _build_libriichi4(mortal_checkout, libriichi4)
        model_4p = akagi4 / "mortal.pth"
        libriichi_4p_path = libriichi4

    if args.mode in ("all", "3p"):
        archive3 = runtime_dir / "release3p.zip"
        akagi3 = runtime_dir / "akagi3"
        if args.force or not akagi3.exists():
            _download_verified(RELEASE_3P_URL, archive3, RELEASE_3P_SHA256)
        _extract_archive(archive3, akagi3, force=args.force)
        sanma_runtime = akagi3

    config_text = render_adapter_toml(
        mortal_checkout=mortal_checkout,
        model_4p=model_4p,
        libriichi_4p_path=libriichi_4p_path,
        sanma_runtime=sanma_runtime,
    )
    if args.force:
        with tempfile.TemporaryDirectory(prefix=".adapter-config-", dir=args.config_out.parent) as work:
            staged = Path(work) / args.config_out.name
            staged.write_text(config_text, encoding="utf-8")
            staged.replace(args.config_out)
    else:
        with args.config_out.open("x", encoding="utf-8") as handle:
            handle.write(config_text)
    print(f"Wrote {args.config_out.resolve()}")
    print(f"Start service with: {launch_command(args.config_out, requires_torch=True)}")


if __name__ == "__main__":
    main()
