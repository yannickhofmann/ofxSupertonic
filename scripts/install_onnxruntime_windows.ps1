$ErrorActionPreference = "Stop"

$ONNX_VERSION = "1.23.2"

$SCRIPT_DIR = Split-Path -Parent $MyInvocation.MyCommand.Path
$ADDON_ROOT = Resolve-Path (Join-Path $SCRIPT_DIR "..")
$LIBS_DIR = Join-Path $ADDON_ROOT "libs"
$ONNX_DIR = Join-Path $LIBS_DIR "onnxruntime"

New-Item -ItemType Directory -Force -Path $LIBS_DIR | Out-Null

$archRaw = [System.Runtime.InteropServices.RuntimeInformation]::ProcessArchitecture

switch ($archRaw) {
    "X64" {
        $FILE = "onnxruntime-win-x64-$ONNX_VERSION.zip"
        $DEST = "win64"
    }
    "Arm64" {
        $FILE = "onnxruntime-win-arm64-$ONNX_VERSION.zip"
        $DEST = "winarm64"
    }
    default {
        Write-Error "Unsupported architecture: $archRaw"
        exit 1
    }
}

$URL = "https://github.com/microsoft/onnxruntime/releases/download/v$ONNX_VERSION/$FILE"

Write-Host "Installing ONNX Runtime $ONNX_VERSION"
Write-Host "Platform: Windows/$archRaw"
Write-Host "Archive : $FILE"

$TMP_DIR = Join-Path ([System.IO.Path]::GetTempPath()) ("onnxruntime_" + [guid]::NewGuid())

try {
    New-Item -ItemType Directory -Force -Path $TMP_DIR | Out-Null

    $ZIP_PATH = Join-Path $TMP_DIR $FILE

    Invoke-WebRequest -Uri $URL -OutFile $ZIP_PATH

    Expand-Archive -Path $ZIP_PATH -DestinationPath $TMP_DIR -Force

    if (Test-Path $ONNX_DIR) {
        Remove-Item -Recurse -Force $ONNX_DIR
    }

    $LIB_DEST = Join-Path $ONNX_DIR "lib\$DEST"

    New-Item -ItemType Directory -Force -Path $LIB_DEST | Out-Null

    $EXTRACTED_DIR = Get-ChildItem -Path $TMP_DIR -Directory |
        Where-Object { $_.Name -like "onnxruntime*" } |
        Select-Object -First 1

    if (-not $EXTRACTED_DIR) {
        Write-Error "Could not find extracted ONNX Runtime directory"
        exit 1
    }

    Copy-Item -Recurse -Force `
        (Join-Path $EXTRACTED_DIR.FullName "include") `
        $ONNX_DIR

    $SRC_LIB_DIR = Join-Path $EXTRACTED_DIR.FullName "lib"

    Get-ChildItem -Path $SRC_LIB_DIR -File |
        Where-Object { $_.Extension -in ".dll", ".lib" } |
        ForEach-Object {
            Copy-Item -Force $_.FullName $LIB_DEST
        }

    $DLL_PATH = Join-Path $LIB_DEST "onnxruntime.dll"

    if (-not (Test-Path $DLL_PATH)) {
        Write-Error "Failed to install onnxruntime.dll into $LIB_DEST"
        exit 1
    }

    Write-Host "Installed ONNX Runtime into $ONNX_DIR"
}
finally {
    if (Test-Path $TMP_DIR) {
        Remove-Item -Recurse -Force $TMP_DIR
    }
}