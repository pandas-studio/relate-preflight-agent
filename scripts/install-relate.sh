#!/usr/bin/env bash
# Install the Relate CLI v1.1.0 binary into .tools/relate-1.1.0/, verified by SHA256.
#
# The checksums below are copied from the release's SHA256SUMS
# (https://github.com/relatedb/relate/releases/tag/v1.1.0). Nothing runs before
# its checksum matches: the download lands in a temporary file, is verified,
# and only then is moved into place. A failed download or a mismatch leaves an
# existing binary untouched.
#
# Usage: scripts/install-relate.sh
# Override the download source (for tests or a mirror): RELATE_DOWNLOAD_BASE=<url>
set -euo pipefail

VERSION="1.1.0"
BASE="${RELATE_DOWNLOAD_BASE:-https://github.com/relatedb/relate/releases/download/v${VERSION}}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST_DIR="${RELATE_INSTALL_DIR:-$REPO/.tools/relate-${VERSION}}"

sha_for() {
  case "$1" in
    relate-linux-amd64)       echo 7c90a2ecbd3c67e6009006332b1dc839a2c70ab00185b604a6b02db45f6600c9 ;;
    relate-linux-arm64)       echo e783e727eb826ba410fd17331c38ab6560c77c701ae2329ea39c1043424205ea ;;
    relate-darwin-amd64)      echo f4188eb0a680f2ff49b215df5aebd34bbf5ecdb905e2f33d713a463a36f4d54b ;;
    relate-darwin-arm64)      echo 49b1b3dc3025e485205586a26103b3b1801403b8a7b53a7e8b8baec4cdb25087 ;;
    relate-windows-amd64.exe) echo 796b78c82d05636a18d7d154d5839cb0b44f3d41eafb04482113d83d1107231f ;;
    *) return 1 ;;
  esac
}

detect_asset() {
  local os arch
  os="$(uname -s)"
  arch="$(uname -m)"
  case "$os" in
    Darwin) os=darwin ;;
    Linux) os=linux ;;
    MINGW*|MSYS*|CYGWIN*) os=windows ;;
    *) echo "unsupported OS: $os" >&2; return 1 ;;
  esac
  case "$arch" in
    x86_64|amd64) arch=amd64 ;;
    arm64|aarch64) arch=arm64 ;;
    *) echo "unsupported architecture: $arch" >&2; return 1 ;;
  esac
  if [ "$os" = windows ]; then
    [ "$arch" = amd64 ] || { echo "unsupported platform: windows-$arch" >&2; return 1; }
    echo "relate-windows-amd64.exe"
  else
    echo "relate-$os-$arch"
  fi
}

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | cut -d' ' -f1
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | cut -d' ' -f1
  else
    echo "neither sha256sum nor shasum is available" >&2
    return 1
  fi
}

ASSET="${RELATE_ASSET:-$(detect_asset)}"
EXPECTED="$(sha_for "$ASSET")" || { echo "no pinned checksum for asset: $ASSET" >&2; exit 1; }
case "$ASSET" in
  *.exe) TARGET="$DEST_DIR/relate.exe" ;;
  *) TARGET="$DEST_DIR/relate" ;;
esac

if [ -f "$TARGET" ]; then
  if [ "$(sha256_of "$TARGET")" = "$EXPECTED" ]; then
    echo "relate $VERSION already installed: $TARGET (checksum ok)"
    exit 0
  fi
  echo "existing $TARGET does not match the pinned checksum; downloading again" >&2
fi

mkdir -p "$DEST_DIR"
TMP="$(mktemp "$DEST_DIR/.download.XXXXXX")"
trap 'rm -f "$TMP"' EXIT

echo "downloading $ASSET from $BASE"
if ! curl -fL --retry 2 --proto '=https,file' -o "$TMP" "$BASE/$ASSET"; then
  echo "download failed: $BASE/$ASSET" >&2
  exit 1
fi

ACTUAL="$(sha256_of "$TMP")"
if [ "$ACTUAL" != "$EXPECTED" ]; then
  echo "checksum mismatch for $ASSET: expected $EXPECTED, got $ACTUAL" >&2
  exit 1
fi

chmod +x "$TMP"
mv -f "$TMP" "$TARGET"
trap - EXIT
echo "installed relate $VERSION: $TARGET"
