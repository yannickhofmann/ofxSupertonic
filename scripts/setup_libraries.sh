#!/usr/bin/env bash
set -euo pipefail

# Linux uses the current runtime package. macOS uses 1.17.1 because newer
# official binaries require libc++ symbols that are unavailable before macOS
# 13.4. Keep the selection platform-specific so Linux is unaffected.
ONNX_VERSION="1.23.2"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ADDON_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
LIBS_DIR="$ADDON_ROOT/libs"
ONNX_DIR="$LIBS_DIR/onnxruntime"

TMP_DIR=""

cleanup() {
    if [[ -n "$TMP_DIR" && -d "$TMP_DIR" ]]; then
        rm -rf "$TMP_DIR"
    fi
}

trap cleanup EXIT

mkdir -p "$LIBS_DIR"

OS="$(uname -s)"
ARCH="$(uname -m)"

case "$ARCH" in
    x86_64|amd64) ARCH="x86_64" ;;
    arm64|aarch64) ARCH="arm64" ;;
    *) echo "Unsupported architecture: $ARCH" >&2; exit 1 ;;
esac

if [[ "$OS" == "Linux" && "$ARCH" == "x86_64" ]]; then
    FILE="onnxruntime-linux-x64-${ONNX_VERSION}.tgz"
    DEST="linux64"
    INCLUDE_DEST="include"
    COMPAT_DEST=""
elif [[ "$OS" == "Linux" && "$ARCH" == "arm64" ]]; then
    FILE="onnxruntime-linux-aarch64-${ONNX_VERSION}.tgz"
    DEST="linuxaarch64"
    INCLUDE_DEST="include"
    COMPAT_DEST="linuxarm64"
elif [[ "$OS" == "Darwin" && "$ARCH" == "arm64" ]]; then
    ONNX_VERSION="1.17.1"
    FILE="onnxruntime-osx-arm64-${ONNX_VERSION}.tgz"
    DEST="macos"
    INCLUDE_DEST="include-macos"
    COMPAT_DEST=""
elif [[ "$OS" == "Darwin" && "$ARCH" == "x86_64" ]]; then
    ONNX_VERSION="1.17.1"
    FILE="onnxruntime-osx-x86_64-${ONNX_VERSION}.tgz"
    DEST="macos"
    INCLUDE_DEST="include-macos"
    COMPAT_DEST=""
else
    echo "Unsupported platform: $OS/$ARCH" >&2
    exit 1
fi

URL="https://github.com/microsoft/onnxruntime/releases/download/v${ONNX_VERSION}/${FILE}"

echo "Installing ONNX Runtime ${ONNX_VERSION}"
echo "Platform: ${OS}/${ARCH}"
echo "Archive : ${FILE}"

TMP_DIR="$(mktemp -d)"

curl -L "$URL" -o "$TMP_DIR/$FILE"
tar -xzf "$TMP_DIR/$FILE" -C "$TMP_DIR"

rm -rf "$ONNX_DIR/$INCLUDE_DEST" "$ONNX_DIR/lib/$DEST"
mkdir -p "$ONNX_DIR/lib/$DEST"

cp -r "$TMP_DIR"/onnxruntime*/include "$ONNX_DIR/$INCLUDE_DEST"
find "$TMP_DIR"/onnxruntime*/lib -maxdepth 1 -type f \( -name '*.dylib' -o -name '*.dylib.*' -o -name '*.so' -o -name '*.so.*' -o -name '*.a' \) \
    -exec cp {} "$ONNX_DIR/lib/$DEST/" \;

if [[ "$OS" == "Darwin" ]]; then
    (
        cd "$ONNX_DIR/lib/$DEST"
        if [[ -f "libonnxruntime.${ONNX_VERSION}.dylib" && ! -e "libonnxruntime.dylib" ]]; then
            ln -s "libonnxruntime.${ONNX_VERSION}.dylib" "libonnxruntime.dylib"
        fi
    )
elif [[ "$OS" == "Linux" ]]; then
    (
        cd "$ONNX_DIR/lib/$DEST"
        versioned_so="$(ls libonnxruntime.so.* 2>/dev/null | head -n 1 || true)"
        if [[ -n "$versioned_so" ]]; then
            if [[ ! -e "libonnxruntime.so" ]]; then
                ln -s "$versioned_so" "libonnxruntime.so"
            fi
            if [[ ! -e "libonnxruntime.so.1" ]]; then
                ln -s "$versioned_so" "libonnxruntime.so.1"
            fi
        fi
    )
fi

if [[ -n "$COMPAT_DEST" ]]; then
    mkdir -p "$ONNX_DIR/lib/$COMPAT_DEST"
    cp -a "$ONNX_DIR/lib/$DEST/." "$ONNX_DIR/lib/$COMPAT_DEST/"
fi

if [[ ! -e "$ONNX_DIR/lib/$DEST/libonnxruntime.so" && ! -e "$ONNX_DIR/lib/$DEST/libonnxruntime.dylib" ]]; then
    echo "Failed to install ONNX Runtime library into $ONNX_DIR/lib/$DEST" >&2
    exit 1
fi

echo "Installed ONNX Runtime into $ONNX_DIR"
