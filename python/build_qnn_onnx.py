# python/build_qnn_onnx.py
# -*- coding: utf-8 -*-
import os
import sys
import onnx
from onnx import TensorProto, helper

output_dir = "output"
out_onnx = os.path.join(output_dir, "physics_step_qnn.onnx")

# 1. すでに生成された HTP コンテキストバイナリ (.bin) をロード
actual_bin = os.path.join(output_dir, "physics_step_htp.bin")
if not os.path.exists(actual_bin):
  if os.path.exists(output_dir):
    for f in os.listdir(output_dir):
      if f.startswith("physics_step_htp") and f.endswith(".bin"):
        actual_bin = os.path.join(output_dir, f)
        break

if not os.path.exists(actual_bin):
  print(f"エラー: {actual_bin} が見つかりません。先に build_htp_binary.ps1 を実行してください。", file=sys.stderr)
  sys.exit(1)

print(f"バイナリ '{actual_bin}' をロード中...", flush=True)
with open(actual_bin, "rb") as f:
  binary_data = f.read()

# 2. 外部パディング入力・出力テンソル定義 (DLCは --preserve_io_datatype により FLOAT32)
shape_in = [1, 1, 22, 22, 42]
shape_out = [1, 1, 20, 20, 40]
inputs = [
    helper.make_tensor_value_info("T", TensorProto.FLOAT, shape_in),
]
outputs = [
    helper.make_tensor_value_info("T_out", TensorProto.FLOAT, shape_out),
]

# ★ ONNX Runtime QNN Provider が 100% 専有認識する属性定義 ★
node = helper.make_node(
    "EPContext",
    inputs=["T"],
    outputs=["T_out"],
    name="QNN_EPContext",
    domain="com.microsoft",
    embed_mode=1,  # 1: binary embedded directly
    ep_cache_context=binary_data,
    source="QNNExecutionProvider",
)

graph = helper.make_graph([node], "QNN_Graph", inputs, outputs)
# Force IR version to 9 to match ONNX Runtime 1.23.2 supported IR version
model = helper.make_model(graph, producer_name="QNN_Builder", ir_version=9)

# com.microsoft ドメインの明示登録
opset_ms = model.opset_import.add()
opset_ms.domain = "com.microsoft"
opset_ms.version = 1

opset_def = model.opset_import.add()
opset_def.domain = ""
opset_def.version = 17

onnx.save(model, out_onnx)
print(f"★ 100% NPUバインドモデル '{out_onnx}' のレイアウト調整完了！")

# 3. ONNX Runtime 1.23.2 互換性パッチの適用
print("互換性パッチを適用中...", flush=True)
with open(out_onnx, "rb") as f:
    data = bytearray(f.read())

# Opsetパッチ (バージョン 24〜30 のものを 17 にダウングレード)
patches_count = 0
for i in range(len(data) - 1):
    if data[i] == 0x10 and (24 <= data[i+1] <= 30):
        old_val = data[i+1]
        data[i+1] = 0x11
        patches_count += 1
        print(f"  [Patch] Changed opset from {old_val} to 17.")

with open(out_onnx, "wb") as f:
    f.write(data)
print(f"★ パッチ完了 (オプセット 26 -> 17 へ {patches_count} 箇所変更)", flush=True)
