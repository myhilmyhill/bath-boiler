# python/export_npu_model_v2.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import numpy as np

# 1. 物理モデルの定義 (外部パディング入力対応版)
class NPUPhysicsModel1DHeat3DLayout(nn.Module):
    def __init__(self):
        super().__init__()
        dz = 1.0
        # Z軸方向(3番目の次元)の1次元ラプラシアンカーネル: shape (1, 1, 3, 3, 3)
        lap_k = torch.zeros((1, 1, 3, 3, 3))
        lap_k[0, 0, 1, 1, 0] = 1.0 / (dz**2)
        lap_k[0, 0, 1, 1, 1] = -2.0 / (dz**2)
        lap_k[0, 0, 1, 1, 2] = 1.0 / (dz**2)
        self.register_buffer('lap_k', lap_k)
        
        # 物理パラメータ
        self.alpha = 0.1                # 熱拡散係数
        self.dt = 0.1                   # タイムステップ (安定限界 Fo = 0.4 <= 0.5 の範囲で最大化)

    def forward(self, T):
        # 入力Tはパディング済み (1, 1, 22, 22, 42)。
        # padding=0 で畳み込みを実行し、出力は (1, 1, 20, 20, 40)
        lap_T = F.conv3d(T, self.lap_k, padding=0)
        
        # 入力Tの内側 (1, 1, 20, 20, 40) をスライス
        T_inner = T[:, :, 1:-1, 1:-1, 1:-1]
        
        # 時間積分 (前進オイラー法)
        T_new = T_inner + self.dt * self.alpha * lap_T
        return T_new

# 2. エクスポート (入力形状は 22, 22, 42)
model = NPUPhysicsModel1DHeat3DLayout().half().eval()
dummy_T = torch.randn(1, 1, 22, 22, 42).half()

output_dir = "output"
os.makedirs(output_dir, exist_ok=True)

torch.onnx.export(
    model, 
    (dummy_T,), 
    os.path.join(output_dir, "physics_step.onnx"), 
    input_names=["T"], 
    output_names=["T_out"], 
    opset_version=17,
    do_constant_folding=False
)

# 3. input_list生成 (キャリブレーション用)
calib_dir = os.path.join(output_dir, "calib_data")
os.makedirs(calib_dir, exist_ok=True)
dummy_T.numpy().tofile(os.path.join(calib_dir, "T.raw"))

with open(os.path.join(output_dir, "input_list.txt"), "w") as f:
    f.write("T:=output/calib_data/T.raw")