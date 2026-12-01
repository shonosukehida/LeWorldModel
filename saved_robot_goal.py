"""Read the fixed flip-mug goal without importing the robot or simulator."""
import cv2
import numpy as np


def validate_goal_config(config):
    if not config.goal_image_path or not config.goal_wrist_image_path or config.get("goal_proprio") is None:
        raise ValueError("Specify goal_image_path, goal_wrist_image_path and goal_proprio for subgoal")


def load_saved_goal(config):
    def rgb(path, label):
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not read {label}goal image: {path}")
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    overhead = rgb(config.goal_image_path, "")
    wrist = rgb(config.goal_wrist_image_path, "wrist ")
    if config.get("goal_proprio") is None:
        raise ValueError("goal_proprio must be specified when using a saved goal image")
    proprio = np.asarray(config.goal_proprio, dtype=np.float32)
    if proprio.shape != (8,):
        raise ValueError(f"goal_proprio must have shape (8,), got {proprio.shape}")
    quat = proprio[3:7]
    norm = float(np.linalg.norm(quat))
    if norm < 1e-8:
        raise ValueError("goal_proprio contains a zero quaternion")
    proprio[3:7] = quat / norm
    if proprio[6] < 0:
        proprio[3:7] *= -1.0
    return overhead, wrist, proprio


def goal_observation(config):
    validate_goal_config(config)
    overhead, wrist, proprio = load_saved_goal(config)
    return dict(goal=overhead[None, None], goal_wrist_pixels=wrist[None, None],
                goal_proprio=proprio[None, None])


def start_sequential_episode(policy, settings):
    side = settings.get("side")
    if side not in ("left", "right"):
        raise ValueError("sequential_goals.side must be left or right")
    observations = {}
    for stage in ("intermediate", "final"):
        config = settings["goals"][side][stage]
        if not all(config.get(key) is not None for key in
                   ("goal_image_path", "goal_wrist_image_path", "goal_proprio")):
            raise ValueError(f"Missing saved goal observation for {side}.{stage}")
        observations[stage] = goal_observation(config)
    policy.sequential.reset(policy, observations)
    final = observations["final"]
    return tuple(final[key][0, 0] for key in ("goal", "goal_wrist_pixels", "goal_proprio"))


def save_sequential_log(h5, sequence):
    group = h5.create_group("sequential_goals")
    if sequence.switch_step is not None:
        group.attrs.update(switch_step=sequence.switch_step, switch_distance=sequence.switch_distance)
    if sequence.measurements:
        steps, stages, distances = zip(*sequence.measurements)
        group["step_idx"] = steps
        group["active_goal"] = np.asarray(stages, dtype="S12")
        group["wrist_l2"] = distances
    if sequence.evaluations:
        for key, values in zip(("evaluation_step", "overhead_cost", "wrist_cost", "prop_cost",
                                "weighted_total_cost"), zip(*sequence.evaluations)):
            group[key] = np.stack(values)


def plot_wrist_distances(path, sequence):
    if not sequence.measurements:
        return
    import matplotlib.pyplot as plt

    steps, _, distances = zip(*sequence.measurements)
    fig, ax = plt.subplots(layout="constrained")
    try:
        ax.plot(steps, distances, label="Measured wrist to grasp goal")
        if sequence.threshold is not None:
            ax.axhline(sequence.threshold, linestyle="--", color="black", label="Threshold")
        if sequence.switch_step is not None:
            ax.axvline(sequence.switch_step, color="tab:orange", label="Switch to final goal")
            ax.scatter(sequence.switch_step, sequence.switch_distance, color="tab:orange")
        ax.set(xlabel="Observation step", ylabel="Wrist latent L2 distance")
        ax.legend()
        fig.savefig(path)
    finally:
        plt.close(fig)
