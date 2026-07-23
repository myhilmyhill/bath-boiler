# python/main.py
import os
import sys
import ctypes
import traceback
import argparse
import numpy as np
import onnxruntime as ort
import matplotlib
matplotlib.use('Agg')  # GUI不要の非インタラクティブバックエンドに固定
import matplotlib.pyplot as plt
import cv2  # OpenCV for visualization window

# 1. 引数解析
parser = argparse.ArgumentParser(description="1D Heat Conduction Simulation")
parser.add_argument("--cpu", action="store_true", help="Run model execution on CPU instead of NPU")
args = parser.parse_args()

# 2. 環境設定
base_dir = os.path.dirname(os.path.abspath(__file__))
workspace_root = os.path.abspath(os.path.join(base_dir, ".."))

# QAIRT SDK path configuration for x64 Python (needed to load QnnHtp.dll and its supporting DLLs)
qairt_dir = r"C:\Users\ebyck\qairt\2.48.0.260626"
lib_dir = os.path.join(qairt_dir, "lib", "x86_64-windows-msvc")
bin_dir = os.path.join(qairt_dir, "bin", "x86_64-windows-msvc")

if os.path.exists(lib_dir) and os.path.exists(bin_dir):
    os.add_dll_directory(lib_dir)
    os.add_dll_directory(bin_dir)

# Set ADSP_LIBRARY_PATH so the NPU driver can locate the signed Hexagon skeleton (.so) files in the workspace root
os.environ["ADSP_LIBRARY_PATH"] = workspace_root + ";" + r"C:\Users\ebyck\qairt\2.48.0.260626\lib\hexagon-v73\unsigned"

# 通常のONNXモデルをロード、またはNPU起動時はQNN EP用コンテキストモデルを優先
if not args.cpu and os.path.exists(os.path.join(workspace_root, "output", "physics_step_qnn.onnx")):
    qnn_onnx = os.path.join(workspace_root, "output", "physics_step_qnn.onnx")
    print(f"★ QNNコンテキストモデルを使用します: {qnn_onnx}")
else:
    qnn_onnx = os.path.join(workspace_root, "output", "physics_step.onnx")
    print(f"★ 通常のONNXモデルを使用します: {qnn_onnx}")

# 3. セッション設定
sess_options = ort.SessionOptions()
if not args.cpu:
    sess_options.add_session_config_entry("session.disable_cpu_fallback", "1")

# QNN Options (Pointing to the matching QAIRT SDK version to avoid context version error 5000)
qnn_options = {
    'backend_path': 'QnnHtp.dll',
    'qnn_context_priority': 'high',
    'profiling_level': 'basic',
    'log_level': 'verbose'
}

try:
    if args.cpu:
        # CPU Execution Providerでセッション構築
        session = ort.InferenceSession(
            qnn_onnx, 
            sess_options=sess_options,
            providers=['CPUExecutionProvider']
        )
    else:
        # QNNプロバイダーでセッション構築
        session = ort.InferenceSession(
            qnn_onnx, 
            sess_options=sess_options,
            providers=[
                ('QNNExecutionProvider', qnn_options),
                'CPUExecutionProvider'
            ]
        )
    print(f"★ セッション確立成功。使用プロバイダー: {session.get_providers()}")
except Exception:
    device_name = "CPU" if args.cpu else "NPU"
    print(f"★ 【致命的エラー】{device_name}セッション確立失敗")
    traceback.print_exc()
    sys.exit(1)

# 4. 初期化 (格子サイズ: Nx=20, Ny=20, Nz=40)
Nx, Ny, Nz = 20, 20, 40
T = np.zeros((1, 1, Nx, Ny, Nz), dtype=np.float32)
# 初期条件: Z=0でT=1, Z!=0でT=0
T[0, 0, :, :, 0] = 1.0

# 4. 描画初期化 (1次元折れ線グラフ - Z軸の温度分布)
device_label = "CPU" if args.cpu else "NPU"
fig, ax = plt.subplots(figsize=(8, 4))
line, = ax.plot(np.arange(Nz), T[0, 0, 10, 10], color='red', lw=2)
ax.set_xlim(0, Nz - 1)
ax.set_ylim(-0.1, 1.1)
ax.set_title(f"1D Heat Conduction (Z-Axis) Simulation ({device_label})")
ax.set_xlabel("z")
ax.set_ylabel("Temperature")
fig.canvas.draw()

# 5. ループ
try:
    step_cnt = 0
    while True:
        # 10倍速にするため、1回の描画につき10ステップの物理シミュレーションを一気に進める
        for _ in range(100):
            # --- 境界条件の適用 (replicateパディングによる Neumann / 断熱境界条件) ---
            # 形状を (1, 1, 20, 20, 40) から (1, 1, 22, 22, 42) へパディング
            # 各次元前後の端点の値を外側に複製(mode='edge')
            T_padded = np.pad(T, ((0,0), (0,0), (1,1), (1,1), (1,1)), mode='edge')
            
            inputs = {
                "T": T_padded.astype(np.float16)
            }
            res = session.run(None, inputs)
            
            # 戻り値はT_outテンソル (1, 1, 20, 20, 40)
            T_new = np.nan_to_num(res[0].astype(np.float32), nan=0.0, posinf=1.0, neginf=-1.0)
            T = np.clip(T_new, 0.0, 1.0)
            
            step_cnt += 1
            if step_cnt <= 3:
                print(f"[DEBUG Step {step_cnt}]")
                print(f"  Input T (Padded) : Min={np.min(inputs['T']):.6f}, Max={np.max(inputs['T']):.6f}")
                print(f"  Output T         : Min={np.min(T):.6f}, Max={np.max(T):.6f}")
                print(f"  Z-profile sample : {T[0, 0, 10, 10, 0:5]}")
        
        # 10ステップ進んだ後に1回だけ描画 (描画負荷を1/10に抑え、実効速度を大きく向上)
        line.set_ydata(T[0, 0, 10, 10])
        fig.canvas.draw()
        
        # メモリバッファから画像データをRGBA配列として取得
        rgba_img = np.asarray(fig.canvas.buffer_rgba())
        # OpenCVで表示するためにBGR形式に変換
        bgr_img = cv2.cvtColor(rgba_img, cv2.COLOR_RGBA2BGR)
        
        cv2.imshow(f"1D Heat Conduction (Z-Axis) Simulation ({device_label})", bgr_img)
        key = cv2.waitKey(30) & 0xFF
        if key == 27:  # ESCキーで終了
            break
        if step_cnt % 100 == 0:
            print(f"Loop Step {step_cnt} | Max Temp: {np.max(T):.4f} | Min Temp: {np.min(T):.4f}")

except KeyboardInterrupt:
    print("\n★ 停止")
except Exception:
    traceback.print_exc()
finally:
    cv2.destroyAllWindows()