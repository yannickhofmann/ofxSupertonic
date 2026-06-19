$ErrorActionPreference = "Stop"

$SCRIPT_DIR = Split-Path -Parent $MyInvocation.MyCommand.Path
$ADDON_ROOT = Resolve-Path (Join-Path $SCRIPT_DIR "..")

if ($args.Count -gt 0) {
    $TARGET_DIR = $args[0]
} else {
    $TARGET_DIR = Join-Path $ADDON_ROOT "example_tts\bin\data\models"
}

$BASE_URL = "https://huggingface.co/Supertone/supertonic-3/resolve/main"

function Download-File {
    param (
        [string]$RelativePath,
        [string]$DestRoot
    )

    $DestPath = Join-Path $DestRoot ($RelativePath -replace "/", "\")
    $DestDir = Split-Path -Parent $DestPath

    New-Item -ItemType Directory -Force -Path $DestDir | Out-Null

    Write-Host "Downloading $RelativePath"

    $Url = "$BASE_URL/$RelativePath`?download=true"

    Invoke-WebRequest `
        -Uri $Url `
        -OutFile $DestPath `
        -UseBasicParsing
}

Write-Host "Preparing Supertonic models in $TARGET_DIR"

New-Item -ItemType Directory -Force -Path $TARGET_DIR | Out-Null

$ONNX_DIR = Join-Path $TARGET_DIR "onnx"
$VOICE_DIR = Join-Path $TARGET_DIR "voice_styles"

New-Item -ItemType Directory -Force -Path $ONNX_DIR | Out-Null
New-Item -ItemType Directory -Force -Path $VOICE_DIR | Out-Null

Download-File "onnx/tts.json" $TARGET_DIR
Download-File "onnx/unicode_indexer.json" $TARGET_DIR
Download-File "onnx/duration_predictor.onnx" $TARGET_DIR
Download-File "onnx/text_encoder.onnx" $TARGET_DIR
Download-File "onnx/vector_estimator.onnx" $TARGET_DIR
Download-File "onnx/vocoder.onnx" $TARGET_DIR

Download-File "voice_styles/M1.json" $TARGET_DIR
Download-File "voice_styles/F1.json" $TARGET_DIR
Download-File "voice_styles/M2.json" $TARGET_DIR
Download-File "voice_styles/F2.json" $TARGET_DIR

Write-Host "Models ready in $TARGET_DIR"