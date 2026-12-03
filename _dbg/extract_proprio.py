import h5py
import numpy as np

dataset_path = (
    "/home/hida/.stable_worldmodel/"
    "datasets/flip_mug/ep200_tm300_multiview_demo/push.h5"
)

episode_idx = 2
timestep = 101

with h5py.File(dataset_path, "r") as f:
    offset = int(f["ep_offset"][episode_idx])
    idx = offset + timestep

    assert int(f["episode_idx"][idx]) == episode_idx
    assert int(f["step_idx"][idx]) == timestep

    proprio = np.asarray(f["proprio"][idx])

    print(f"Episode: {episode_idx}")
    print(f"Timestep: {timestep}")
    print(f"Global index: {idx}")

    print("\ngoal_proprio:")

    labels = [
        "x", "y", "z",
        "qx", "qy", "qz", "qw",
        "gripper"
    ]

    for label, value in zip(labels, proprio):
        print(f"  - {float(value):.9f}  # {label}")