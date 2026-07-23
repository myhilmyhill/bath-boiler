$ErrorActionPreference = "Stop"
$PWD = Get-Location
$QAIRT_ROOT = "C:\Users\ebyck\qairt\2.48.0.260626"
$PYTHON = ".\venv\Scripts\python.exe"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONPATH = "$QAIRT_ROOT\lib\python;$env:PYTHONPATH"

# 出力フォルダの作成
if (!(Test-Path "output")) {
    New-Item -ItemType Directory -Path "output" | Out-Null
}

# パスの定義 (エスケープ回避のため相対パスを使用)
$ONNX_PATH = "output\physics_step.onnx"
$DLC_PATH = "output\physics_step.dlc"
$QUANT_DLC = "output\physics_step_quantized.dlc"
$INPUT_LIST = "output\input_list.txt"

Write-Host "--- 強制ビルド開始: $PWD ---" -ForegroundColor Cyan

# Step 1: 生成 (PyTorch未検出時は既存の physics_step.onnx を流用)
try {
    & $PYTHON "python/export_npu_model_v2.py"
} catch {
    if (Test-Path $ONNX_PATH) {
        Write-Host "[警告] PyTorch (torch) がインストールされていません。既存の $ONNX_PATH を使用して続行します。" -ForegroundColor Yellow
    } else {
        Write-Error "エラー: export_npu_model_v2.py の実行に失敗しました。また、既存の physics_step.onnx も見つかりません。"
        throw $_
    }
}

# Step 2: 変換 (入力シェイプを 1,1,22,22,42 に指定)
& $PYTHON "$QAIRT_ROOT\bin\x86_64-windows-msvc\qairt-converter" -i $ONNX_PATH -o $DLC_PATH -s T 1,1,22,22,42

# Step 3: 量子化
& $PYTHON "$QAIRT_ROOT\bin\x86_64-windows-msvc\qairt-quantizer" --input_dlc $DLC_PATH --output_dlc $QUANT_DLC --target_backend HTP --input_list $INPUT_LIST --preserve_io_datatype

# Step 4: QAIRT generator で HTP コンテキストバイナリ (.bin) を抽出生成
Write-Host "HTP コンテキストバイナリを生成中..." -ForegroundColor Cyan
$gen_exe = "$QAIRT_ROOT\bin\x86_64-windows-msvc\qnn-context-binary-generator.exe"
$htp_dll = "$QAIRT_ROOT\lib\x86_64-windows-msvc\QnnHtp.dll"
$model_dll = "$QAIRT_ROOT\lib\x86_64-windows-msvc\QnnModelDlc.dll"

$cmd = @(
    "--backend", $htp_dll,
    "--model", $model_dll,
    "--dlc_path", $QUANT_DLC,
    "--output_dir", "output",
    "--binary_file", "physics_step_htp"
)
& $gen_exe $cmd

# Step 5: ONNX Runtime 用コンテキストモデルの生成と互換パッチ適用
& $PYTHON "python/build_qnn_onnx.py"

Write-Host "--- 全プロセス完了 ---" -ForegroundColor Green