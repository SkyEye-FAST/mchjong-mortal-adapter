#!/bin/sh
set -eu

REPO="${MCHJONG_REPO:-SkyEye-FAST/mchjong-mortal-adapter}"
VERSION="${MCHJONG_VERSION:-latest}"
INSTALL_DIR="${MCHJONG_INSTALL_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/mchjong-mortal-adapter}"
BIN_DIR="${MCHJONG_BIN_DIR:-$HOME/.local/bin}"
ARCHIVE_URL="${MCHJONG_ARCHIVE_URL:-}"
EXPECTED_SHA256="${MCHJONG_SHA256:-}"
NO_VERIFY="${MCHJONG_NO_VERIFY:-0}"
SOURCE_INSTALL="uv tool install git+https://github.com/SkyEye-FAST/mchjong-mortal-adapter.git"
APP="mchjong-mortal-adapter"

say() {
    printf '%s\n' "$*"
}

die() {
    printf 'Error: %s\n' "$*" >&2
    exit 1
}

download_file() {
    if command -v curl >/dev/null 2>&1; then
        status=0
        http_code="$(curl -fsSL --retry 3 --connect-timeout 15 -w '%{http_code}' -o "$2" -- "$1" 2>"$TMP_DIR/download.log")" || status=$?
        [ "$status" -eq 0 ] && return 0
        case "$status:$http_code" in
            22:404|22:410|37:000) return 2 ;;
        esac
        cat "$TMP_DIR/download.log" >&2
    elif command -v wget >/dev/null 2>&1; then
        status=0
        wget --server-response --timeout=15 --tries=4 -O "$2" -- "$1" 2>"$TMP_DIR/wget.log" || status=$?
        [ "$status" -eq 0 ] && return 0
        http_code="$(awk '$1 ~ /^HTTP\// {code = $2} END {print code}' "$TMP_DIR/wget.log")"
        case "$status:$http_code" in
            8:404|8:410) return 2 ;;
        esac
        cat "$TMP_DIR/wget.log" >&2
    else
        die "Either curl or wget is required to download release archives."
    fi
    return 1
}

compute_sha256() {
    if command -v sha256sum >/dev/null 2>&1; then
        digest="$(sha256sum <"$1")" || return 1
    elif command -v shasum >/dev/null 2>&1; then
        digest="$(shasum -a 256 <"$1")" || return 1
    else
        die "Install sha256sum or shasum to verify the archive."
    fi
    printf '%s' "${digest%% *}"
}

normalize_sha256() {
    printf '%s' "$1" | tr '[:upper:]' '[:lower:]'
}

quote_sh_single() {
    printf '%s' "$1" | sed "s/'/'\"'\"'/g"
}

detect_target() {
    os_name="$(uname -s)" || die "Could not detect the operating system."
    arch_name="$(uname -m)" || die "Could not detect the architecture."
    case "$os_name:$arch_name" in
        Linux:x86_64|Linux:amd64) printf '%s' linux-x64 ;;
        Linux:aarch64|Linux:arm64) printf '%s' linux-arm64 ;;
        Darwin:aarch64|Darwin:arm64) printf '%s' macos-arm64 ;;
        *)
            die "No pre-built bundle for $os_name $arch_name. Install from source with: $SOURCE_INSTALL"
            ;;
    esac
}

TARGET="$(detect_target)"
ARCHIVE_NAME="$APP-$TARGET.tar.gz"

if [ -z "$ARCHIVE_URL" ]; then
    if [ "$VERSION" = "latest" ]; then
        RELEASE_BASE="https://github.com/${REPO}/releases/latest/download"
    else
        RELEASE_BASE="https://github.com/${REPO}/releases/download/${VERSION}"
    fi
    ARCHIVE_URL="${RELEASE_BASE}/${ARCHIVE_NAME}"
else
    asset_url="${ARCHIVE_URL%%[?#]*}"
    RELEASE_BASE="${asset_url%/*}"
    ARCHIVE_NAME="${asset_url##*/}"
fi

TMP_DIR="$(mktemp -d)"
STAGE=""
LOCK=""
LAUNCHER_TMP=""
COMMITTED=0
cleanup() {
    if [ "$COMMITTED" -eq 0 ] && [ -n "$LOCK" ]; then
        if [ ! -e "$BUNDLE_SRC" ] && [ -f "$INSTALL_DIR/$APP" ]; then
            # The staged bundle was published. Move it aside before restoring the backup.
            mv "$INSTALL_DIR" "$BUNDLE_SRC" || printf 'Error: Could not move the replacement aside.\n' >&2
        fi
        if [ -n "$STAGE" ] && [ -d "$STAGE/previous" ]; then
            if [ -e "$INSTALL_DIR" ] || ! mv "$STAGE/previous" "$INSTALL_DIR"; then
                printf 'Error: Could not restore the previous install. It is saved at %s/previous\n' "$STAGE" >&2
                STAGE=""
            fi
        fi
    fi
    [ -z "$LAUNCHER_TMP" ] || rm -rf "$LAUNCHER_TMP" || :
    [ -z "$STAGE" ] || rm -rf "$STAGE" || :
    [ -z "$LOCK" ] || rmdir "$LOCK" || :
    rm -rf "$TMP_DIR" || :
}
trap cleanup 0
trap 'exit 1' HUP INT TERM

ARCHIVE_PATH="${TMP_DIR}/archive.tar.gz"
CHECKSUMS_PATH="${TMP_DIR}/SHA256SUMS.txt"

say "Downloading mchjong-mortal-adapter (${TARGET}, version=${VERSION})..."
if ! download_file "$ARCHIVE_URL" "$ARCHIVE_PATH"; then
    die "Failed to download $ARCHIVE_URL. Check the release or install from source with: $SOURCE_INSTALL"
fi

want_sha="$EXPECTED_SHA256"
if [ "${MCHJONG_SHA256+x}" != x ] && [ "$NO_VERIFY" != "1" ]; then
    if download_file "$RELEASE_BASE/SHA256SUMS.txt" "$CHECKSUMS_PATH"; then
        want_sha="$(awk -v name="$ARCHIVE_NAME" '
            { sub(/\r$/, ""); file = $0; sub(/^[^[:space:]]+[[:space:]]+\*?/, "", file) }
            file == name { count++; print $1 }
            END { if (count != 1) exit 1 }
        ' "$CHECKSUMS_PATH")" || die "Expected exactly one checksum for $ARCHIVE_NAME in SHA256SUMS.txt."
    else
        [ "$?" -eq 2 ] || die "Could not download SHA256SUMS.txt from $RELEASE_BASE."
        say "Warning: SHA256SUMS.txt not found alongside the archive."
    fi
fi
if [ -n "$want_sha" ] || [ "${MCHJONG_SHA256+x}" = x ]; then
    case "$want_sha" in
        *[!0-9a-fA-F]*) die "Expected a 64-digit hexadecimal SHA-256 checksum." ;;
    esac
    [ "${#want_sha}" -eq 64 ] || die "Expected a 64-digit hexadecimal SHA-256 checksum."
    want_sha="$(normalize_sha256 "$want_sha")"
    actual_sha="$(compute_sha256 "$ARCHIVE_PATH")" || die "Could not hash the downloaded archive."
    [ "$actual_sha" = "$want_sha" ] || die "SHA-256 mismatch: expected $want_sha, got $actual_sha"
    say "Verified archive SHA-256 ($actual_sha)."
fi

case "$INSTALL_DIR" in /*) ;; *) INSTALL_DIR="$PWD/$INSTALL_DIR" ;; esac
case "$BIN_DIR" in /*) ;; *) BIN_DIR="$PWD/$BIN_DIR" ;; esac
install_parent="$(dirname "$INSTALL_DIR")"
install_name="$(basename "$INSTALL_DIR")"
case "$install_name" in /|.|..) die "Choose a dedicated install directory." ;; esac
mkdir -p "$install_parent"
install_parent="$(cd -P "$install_parent" && pwd -P)"
INSTALL_DIR="${install_parent%/}/$install_name"
STAGE="$(mktemp -d "${install_parent%/}/.mchjong-stage.XXXXXX")"
BUNDLE_SRC="$STAGE/extract/$APP"
mkdir "$STAGE/extract"
tar -xzf "$ARCHIVE_PATH" -C "$STAGE/extract"
[ ! -L "$BUNDLE_SRC" ] && [ ! -L "$BUNDLE_SRC/$APP" ] && [ -f "$BUNDLE_SRC/$APP" ] ||
    die "Unexpected archive layout: missing $APP executable."
chmod +x "$BUNDLE_SRC/$APP"

lock_path="${install_parent%/}/.$install_name.install-lock"
mkdir "$lock_path" || die "Could not lock $INSTALL_DIR for installation."
LOCK="$lock_path"
[ ! -L "$INSTALL_DIR" ] && { [ ! -e "$INSTALL_DIR" ] || [ -d "$INSTALL_DIR" ]; } ||
    die "Install destination must be a directory: $INSTALL_DIR"

mkdir -p "$BIN_DIR"
BIN_DIR="$(cd -P "$BIN_DIR" && pwd -P)"
LAUNCHER="${BIN_DIR%/}/$APP"
[ "$LAUNCHER" != "$INSTALL_DIR/$APP" ] || die "Choose a BIN_DIR separate from the executable."
[ ! -d "$LAUNCHER" ] || die "Launcher destination is a directory: $LAUNCHER"

for name in adapter.toml runtime; do
    if [ -e "$INSTALL_DIR/$name" ] || [ -L "$INSTALL_DIR/$name" ]; then
        rm -rf "$BUNDLE_SRC/$name"
        cp -pPR "$INSTALL_DIR/$name" "$BUNDLE_SRC/$name"
    fi
done

case "$LAUNCHER" in
    "$INSTALL_DIR/"*)
        STAGED_LAUNCHER="$BUNDLE_SRC/${LAUNCHER#"$INSTALL_DIR/"}"
        mkdir -p "$(dirname "$STAGED_LAUNCHER")"
        launcher_parent="$(cd -P "$(dirname "$STAGED_LAUNCHER")" && pwd -P)"
        case "$launcher_parent/" in
            "$BUNDLE_SRC/"*) ;;
            *) die "Staged launcher directory points outside the bundle." ;;
        esac
        rm -f "$STAGED_LAUNCHER"
        ;;
    *)
        LAUNCHER_TMP="$(mktemp -d "${BIN_DIR%/}/.mchjong-launcher.XXXXXX")"
        STAGED_LAUNCHER="$LAUNCHER_TMP/$APP"
        ;;
esac
ESCAPED_EXE="$(quote_sh_single "$INSTALL_DIR/$APP")"
cat >"$STAGED_LAUNCHER" <<EOF
#!/bin/sh
exec '${ESCAPED_EXE}' "\$@"
EOF
chmod +x "$STAGED_LAUNCHER"

if [ -d "$INSTALL_DIR" ]; then
    mv "$INSTALL_DIR" "$STAGE/previous"
fi
mv "$BUNDLE_SRC" "$INSTALL_DIR" || die "Failed to install bundle into $INSTALL_DIR."
if [ -n "$LAUNCHER_TMP" ]; then
    mv -f "$STAGED_LAUNCHER" "$LAUNCHER" || die "Failed to publish launcher at $LAUNCHER."
fi
COMMITTED=1

say ""
say "Installed mchjong-mortal-adapter into: $INSTALL_DIR"
say "Launcher created at: $LAUNCHER"
case ":${PATH:-}:" in
    *":${BIN_DIR}:"*) ;;
    *)
        say "Add ${BIN_DIR} to your PATH if needed:"
        say "  export PATH='$(quote_sh_single "$BIN_DIR")':\"\$PATH\""
        ;;
esac
say "Next steps:"
say "  1. Copy ${INSTALL_DIR}/adapter.example.toml to ${INSTALL_DIR}/adapter.toml if it doesn't exist"
say "  2. Place your native extensions and .onnx weights under ${INSTALL_DIR}/runtime/"
say "  3. Run: mchjong-mortal-adapter --config '$(quote_sh_single "$INSTALL_DIR/adapter.toml")'"
