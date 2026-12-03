import sys
from pathlib import Path
import csv

import cv2
import h5py
import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from tqdm import tqdm
from PIL import Image
from torchvision import tv_tensors

# LeWorldModelのルートディレクトリ
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import stable_worldmodel as swm
from utils import get_eval_img_preprocessor


# ==========================================
# 設定
# ==========================================

DATASET_PATH = (
    "/home/shonosukehida/.stable_worldmodel/"
    "datasets/flip_mug/ep200_tm300_multiview_demo/push.h5"
)

# 評価対象のエピソード
EPISODE_IDX = 1

# サブゴールの手先画像
GOAL_WRIST_PATH = "/home/shonosukehida/work/LeWorldModel/config/eval/goal_state/flip_mug/sub_goal/right/wrist.png"

# 世界モデルのチェックポイント
WM_CHECKPOINT = (
    "/home/shonosukehida/.stable_worldmodel/"
    "checkpoints/flip_mug/"
    "ep100_tm300_multiview_play_normal_brightness/"
    "seed_41/lewm20261103_155756/"
    "lewm_epoch_10_object.ckpt"
)

IMG_SIZE = 224
DEVICE = "cuda"

# 出力動画のFPS
FPS = 10

# 閾値（Noneの場合は表示しない）
WRIST_THRESHOLD = None

# 出力ディレクトリ
OUTPUT_DIR = (
    ROOT / "_dbg" / "wrist_distance_results"
    / f"episode_{EPISODE_IDX:03d}"
)


# ==========================================
# 画像変換
# ==========================================

def to_rgb_uint8(image):

    image = np.asarray(image)

    # CHW -> HWC
    if image.shape[0] == 3:
        image = image.transpose(1, 2, 0)

    return np.clip(image, 0, 255).astype(np.uint8)


# ==========================================
# 世界モデルの読み込み
# ==========================================

def load_world_model():

    checkpoint = str(WM_CHECKPOINT)

    # AutoCostModelが_object.ckptを補完する
    if checkpoint.endswith("_object.ckpt"):
        checkpoint = checkpoint[:-len("_object.ckpt")]

    model = swm.policy.AutoCostModel(checkpoint)

    model = model.to(DEVICE)
    model.eval()
    model.requires_grad_(False)

    return model


# ==========================================
# Wrist潜在表現の取得
# ==========================================

@torch.inference_mode()
def encode_wrist(model, preprocessor, image):

    image = np.asarray(image)

    # HWC -> CHW
    if image.shape[-1] == 3:
        image = image.transpose(2, 0, 1)

    image = np.array(image, copy=True, order="C")

    image = tv_tensors.Image(
        torch.from_numpy(image)
    )

    # 既存のWM評価時の画像前処理
    image = preprocessor(image)

    # (C, H, W) -> (1, C, H, W)
    image = image.unsqueeze(0).to(DEVICE)

    # Wrist ViT Encoder
    encoder_output = model.wrist_encoder(
        image,
        interpolate_pos_encoding=True,
    )

    # CLS tokenを取得
    features = encoder_output.last_hidden_state[:, 0]

    # Wrist Projector
    z_wrist = model.wrist_projector(features)

    return z_wrist.squeeze(0)


# ==========================================
# メイン処理
# ==========================================

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading world model...")

    model = load_world_model()

    preprocessor = get_eval_img_preprocessor(
        IMG_SIZE
    )

    # --------------------------------------
    # サブゴール画像の読み込み
    # --------------------------------------

    goal_wrist = np.asarray(
        Image.open(GOAL_WRIST_PATH).convert("RGB")
    )

    goal_latent = encode_wrist(
        model,
        preprocessor,
        goal_wrist,
    )

    print("Goal latent shape:", goal_latent.shape)

    # --------------------------------------
    # データセットの読み込み
    # --------------------------------------

    with h5py.File(DATASET_PATH, "r") as f:

        if not 0 <= EPISODE_IDX < len(f["ep_len"]):
            raise ValueError("Invalid episode index")

        episode_length = int(
            f["ep_len"][EPISODE_IDX]
        )

        offset = int(
            f["ep_offset"][EPISODE_IDX]
        )

        indices = np.arange(
            offset,
            offset + episode_length
        )

        steps = np.asarray(
            f["step_idx"][indices]
        )

        print("Episode index:", EPISODE_IDX)
        print("Episode length:", episode_length)
        print("Episode offset:", offset)

        distances = []

        # ----------------------------------
        # 全stepのWrist潜在L2距離を計算
        # ----------------------------------

        for idx in tqdm(
            indices,
            desc="Computing latent distances"
        ):

            wrist_image = f["wrist_pixels"][idx]

            z_wrist = encode_wrist(
                model,
                preprocessor,
                wrist_image,
            )

            distance = torch.linalg.vector_norm(
                z_wrist - goal_latent,
                ord=2,
            ).item()

            if not np.isfinite(distance):
                raise ValueError("Nonfinite distance")

            distances.append(distance)

        distances = np.asarray(distances)

        # ----------------------------------
        # CSV保存
        # ----------------------------------

        csv_path = OUTPUT_DIR / "wrist_distance.csv"

        with open(csv_path, "w", newline="") as file:

            writer = csv.writer(file)

            writer.writerow([
                "timestep",
                "wrist_l2"
            ])

            writer.writerows(
                zip(steps, distances)
            )

        # ----------------------------------
        # 動画レイアウトの準備
        # ----------------------------------

        fig = plt.figure(
            figsize=(12.8, 9),
            dpi=100,
        )

        gs = fig.add_gridspec(
            2, 2,
            height_ratios=[1, 0.65],
        )

        ax_overhead = fig.add_subplot(gs[0, 0])
        ax_wrist = fig.add_subplot(gs[0, 1])
        ax_graph = fig.add_subplot(gs[1, :])

        # 俯瞰画像
        overhead_artist = ax_overhead.imshow(
            to_rgb_uint8(
                f["pixels"][indices[0]]
            )
        )

        # 手先画像
        wrist_artist = ax_wrist.imshow(
            to_rgb_uint8(
                f["wrist_pixels"][indices[0]]
            )
        )

        ax_overhead.set_title("Overhead")
        ax_wrist.set_title("Wrist")

        ax_overhead.axis("off")
        ax_wrist.axis("off")

        # ----------------------------------
        # 潜在距離グラフ
        # ----------------------------------

        ax_graph.plot(
            steps,
            distances,
            color="tab:blue",
            label="Wrist latent L2 distance",
        )

        # 現在のtimestepを示す縦線
        cursor = ax_graph.axvline(
            steps[0],
            color="red",
            linestyle="--",
        )

        # 現在の潜在距離を示す点
        point, = ax_graph.plot(
            [steps[0]],
            [distances[0]],
            "ro",
        )

        # 閾値の表示
        if WRIST_THRESHOLD is not None:

            ax_graph.axhline(
                WRIST_THRESHOLD,
                color="orange",
                linestyle="--",
                label=f"Threshold: {WRIST_THRESHOLD}",
            )

        ymax = max(
            float(distances.max()),
            WRIST_THRESHOLD or 0,
        )

        ax_graph.set_xlim(
            steps[0],
            steps[-1],
        )

        ax_graph.set_ylim(
            0,
            max(ymax * 1.1, 0.01),
        )

        ax_graph.set_xlabel("Timestep")
        ax_graph.set_ylabel("L2 Norm")

        ax_graph.grid(alpha=0.3)
        ax_graph.legend(loc="upper right")

        # timestepと潜在距離の数値表示
        title = fig.suptitle(
            "",
            fontsize=17,
            fontweight="bold",
        )

        fig.tight_layout(
            rect=[0, 0, 1, 0.95]
        )

        fig.canvas.draw()

        width, height = fig.canvas.get_width_height()

        # ----------------------------------
        # 動画保存
        # ----------------------------------

        video_path = OUTPUT_DIR / "wrist_distance.mp4"

        writer = cv2.VideoWriter(
            str(video_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            FPS,
            (width, height),
        )

        if not writer.isOpened():

            plt.close(fig)

            raise RuntimeError(
                "Could not open VideoWriter"
            )

        try:

            for i, idx in enumerate(tqdm(
                indices,
                desc="Rendering video",
            )):

                # 俯瞰画像を更新
                overhead_artist.set_data(
                    to_rgb_uint8(f["pixels"][idx])
                )

                # 手先画像を更新
                wrist_artist.set_data(
                    to_rgb_uint8(f["wrist_pixels"][idx])
                )

                # グラフの縦線を更新
                cursor.set_xdata(
                    [steps[i], steps[i]]
                )

                # グラフの点を更新
                point.set_data(
                    [steps[i]],
                    [distances[i]]
                )

                # timestepと距離の数値を更新
                title.set_text(
                    f"Episode: {EPISODE_IDX:03d}"
                    f"    |    Timestep: {steps[i]}"
                    f"    |    L2: {distances[i]:.4f}"
                )

                fig.canvas.draw()

                rgba = np.asarray(
                    fig.canvas.buffer_rgba()
                )

                bgr = cv2.cvtColor(
                    rgba,
                    cv2.COLOR_RGBA2BGR,
                )

                writer.write(bgr)

        finally:

            writer.release()
            plt.close(fig)

        # ----------------------------------
        # 静止グラフの保存
        # ----------------------------------

        fig, ax = plt.subplots(
            figsize=(12, 4)
        )

        ax.plot(
            steps,
            distances,
            label="Wrist latent L2 distance",
        )

        if WRIST_THRESHOLD is not None:

            ax.axhline(
                WRIST_THRESHOLD,
                color="orange",
                linestyle="--",
                label=f"Threshold: {WRIST_THRESHOLD}",
            )

        ax.set_xlabel("Timestep")
        ax.set_ylabel("Wrist latent L2 distance")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.3)
        ax.legend()

        fig.tight_layout()

        fig.savefig(
            OUTPUT_DIR / "wrist_distance.png",
            dpi=150,
        )

        plt.close(fig)

    # --------------------------------------
    # 結果表示
    # --------------------------------------

    print("\nDone!")
    print("Output:", OUTPUT_DIR.resolve())
    print("Min distance:", distances.min())
    print("Max distance:", distances.max())
    print("Min distance step:", steps[distances.argmin()])


if __name__ == "__main__":
    main()