import h5py

path = "/home/shonosukehida/.stable_worldmodel/datasets/flip_mug/ep200_tm300_multiview_demo/push.h5"

with h5py.File(path, "r") as f:
    for key in f.keys():
        print(f"{key:25s} shape={str(f[key].shape):25s} dtype={f[key].dtype}")

    print("\nep_len:", f["ep_len"][:5])
    print("ep_offset:", f["ep_offset"][:5])

    print("\nPixels range:",
          f["pixels"][0].min(),
          f["pixels"][0].max())

    print("Wrist pixels range:",
          f["wrist_pixels"][0].min(),
          f["wrist_pixels"][0].max())

    print("Proprio:", f["proprio"][0])