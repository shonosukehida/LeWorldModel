
import h5py
import numpy as np
from PIL import Image
from pathlib import Path
import csv

# ==============================
# 設定
# ==============================

dataset_path = (
    "/home/shonosukehida/.stable_worldmodel/"
    "datasets/flip_mug/ep200_tm300_multiview_demo/push.h5"
)

episode_idx = 1
start_step = 100
end_step = 150  # 終了stepを含む

output_dir = Path("./extracted_frames") / f"episode_{episode_idx:03d}"

# ==============================
# 画像変換
# ==============================

def to_uint8_image(img):
    # CHW -> HWC
    img = np.asarray(img).transpose(1, 2, 0)

    # float32 -> uint8
    return np.clip(img, 0, 255).astype(np.uint8)

# ==============================
# 保存処理
# ==============================

with h5py.File(dataset_path, "r") as f:

    # エピソード情報を取得
    num_episodes = len(f["ep_len"])

    if not 0 <= episode_idx < num_episodes:
        raise ValueError("Invalid episode_idx")

    episode_length = int(f["ep_len"][episode_idx])
    episode_offset = int(f["ep_offset"][episode_idx])

    if not 0 <= start_step <= end_step < episode_length:
        raise ValueError("Invalid step range")

    overhead_dir = output_dir / "overhead"
    wrist_dir = output_dir / "wrist"

    overhead_dir.mkdir(parents=True, exist_ok=True)
    wrist_dir.mkdir(parents=True, exist_ok=True)

    pixels = f["pixels"]
    wrist_pixels = f["wrist_pixels"]
    proprio = f["proprio"]

    with open(output_dir / "proprio.csv", "w", newline="") as csvfile:

        writer = csv.writer(csvfile)

        writer.writerow([
            "step", "x", "y", "z",
            "qx", "qy", "qz", "qw", "gripper"
        ])

        for step in range(start_step, end_step + 1):

            idx = episode_offset + step

            overhead_img = to_uint8_image(pixels[idx])
            wrist_img = to_uint8_image(wrist_pixels[idx])
            prop = np.asarray(proprio[idx])

            filename = f"step_{step:03d}.png"

            Image.fromarray(overhead_img).save(
                overhead_dir / filename
            )

            Image.fromarray(wrist_img).save(
                wrist_dir / filename
            )

            writer.writerow([step, *prop.tolist()])

            print(f"Saved: episode={episode_idx}, step={step}")

print(f"\nOutput directory: {output_dir.resolve()}")
print("Done!")
