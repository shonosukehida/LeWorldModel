"""Single-robot stage switching, real checkpoint dry run and legacy parity."""
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import cv2
import h5py
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from saved_robot_goal import start_sequential_episode
from stable_worldmodel import policy as policies
from test_gpc_opt_integration import components, info, make
from test_jepa_dp import synthetic
from test_jepa_gpc_proprio import proposal
from test_offline_gpc_eval import ROOT, REAL_DATA, REAL_DP, REAL_WM, REAL_STATS


def settings(tmp_path):
    cfg = OmegaConf.load(ROOT / "config/eval/flip_mug_sequential.yaml").gpc
    for side, values in (("left", [10, 20]), ("right", [30, 40])):
        for stage, value in zip(("intermediate", "final"), values):
            image = tmp_path / f"{side}_{stage}.png"
            cv2.imwrite(str(image), np.full((4, 4, 3), value, np.uint8))
            cfg.sequential_goals.goals[side][stage] = dict(
                goal_image_path=str(image), goal_wrist_image_path=str(image),
                goal_proprio=[0, 0, 0, 0, 0, 0, 1, value / 100])
    cfg.sequential_goals.wrist_threshold = 0
    return cfg


@pytest.mark.parametrize("side,grasp", [("left", 10), ("right", 30)])
@pytest.mark.parametrize("rank,opt", [(True, False), (True, True), (False, True)])
def test_stages_and_evaluation(tmp_path, side, grasp, rank, opt):
    cfg = settings(tmp_path)
    cfg.sequential_goals.side = side
    cfg.rank, cfg.opt = {"enabled": rank}, {"enabled": opt, "num_steps": 1}
    dp, wm = components()
    wm.overhead_projector = torch.nn.Linear(3, 3)
    wm.wrist_projector = torch.nn.Linear(3, 3)
    policy = make(policies.GPCPolicy, dp, wm, cfg)
    seq = policy.sequential
    start_sequential_episode(policy, cfg.sequential_goals)
    assert seq.stage == "intermediate"
    obs = info()
    del obs["smoothness_history"]
    for step, value in enumerate([0, grasp, 0]):
        obs["step_idx"] = np.array([[step]])
        obs["wrist_pixels"].fill(value)
        with patch.object(policy, "rollout", wraps=policy.rollout) as rollout:
            policy.get_action_chunk(obs)
        assert seq.stage == ("intermediate" if step == 0 else "final")
        index, overhead, wrist, prop, total = seq.evaluations[-1]
        assert index == step and rollout.called
        np.testing.assert_allclose(total, wrist if step == 0 else overhead + wrist + prop, rtol=1e-6)
        assert policy.best_idx.item() == total.argmin()
    assert seq.switch_step == 1 and seq.switch_distance == 0
    assert seq.measurements[-1][2] > 0
    start_sequential_episode(policy, cfg.sequential_goals)
    assert seq.stage == "intermediate" and seq.switch_step is None
    assert not seq.measurements and not seq.evaluations


def test_guard_precedes_robot_initialization(tmp_path):
    import eval_real_robot as robot
    cfg = settings(tmp_path)
    cfg.sequential_goals.wrist_threshold = None
    config = OmegaConf.create(dict(gpc=cfg, policy_type="gpc", eval=dict(real_robot=dict(dry_run=False))))
    with patch.object(robot, "XArmInferenceEnv") as hardware, pytest.raises(ValueError, match="wrist_threshold"):
        robot.run.__wrapped__(config)
    hardware.assert_not_called()


@pytest.mark.skipif(not all(p.exists() for p in (REAL_DATA, REAL_DP, Path(f"{REAL_WM}_object.ckpt"), REAL_STATS)),
                    reason="Local multiview dataset and checkpoints required")
def test_checkpoint_chunk_dry_run(tmp_path):
    """Run the CLI with recorded images as stand-in goal observations."""
    dataset = tmp_path / "episode.h5"
    with h5py.File(REAL_DATA) as source, h5py.File(dataset, "w") as target:
        for key in ("episode_idx", "step_idx", "pixels", "wrist_pixels", "proprio", "action_cartesian"):
            target[key] = source[key][:3]
    args = [sys.executable, "eval_real_robot.py", "--config-name", "flip_mug_sequential",
            f"eval.real_robot.dry_run_dataset_path={dataset}", f"eval.real_robot.output_dir={tmp_path}",
            f"hydra.run.dir={tmp_path}/hydra", "gpc.rank.enabled=true", "gpc.opt.num_steps=1",
            "eval.real_robot.dry_run_num_candidates=2", "eval.real_robot.dp_execute_steps=3",
            "gpc.sequential_goals.wrist_threshold=0"]
    with h5py.File(dataset) as f:
        for stage, row in (("intermediate", 1), ("final", 2)):
            prefix = f"gpc.sequential_goals.goals.left.{stage}"
            for key, field in (("pixels", "goal_image_path"), ("wrist_pixels", "goal_wrist_image_path")):
                from offline_dp_eval import dataset_images_to_hwc
                rgb = dataset_images_to_hwc(f[key][row:row+1], key)[0].astype(np.uint8)
                path = tmp_path / f"{stage}_{key}.png"
                cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                args.append(f"{prefix}.{field}={path}")
            args.append(f"{prefix}.goal_proprio={f['proprio'][row].tolist()}")
    subprocess.run(args, cwd=ROOT, check=True)
    archive = next(tmp_path.rglob("chunk_rollout.h5"))
    assert (archive.parent / "wrist_distance.png").is_file()
    with h5py.File(archive) as f:
        seq = f["sequential_goals"]
        assert seq["active_goal"].asstr()[:].tolist() == ["intermediate", "final", "final"]
        assert seq.attrs["switch_step"] == seq["step_idx"][1]
        assert seq.attrs["switch_distance"] == 0
        np.testing.assert_array_equal(seq["evaluation_step"], f["chunk_start_steps"])
        assert len(seq["evaluation_step"]) == 2
        np.testing.assert_allclose(seq["weighted_total_cost"], -f["candidate_rewards"][:])
        np.testing.assert_array_equal(f["chunk_valid_mask"], [[True, False, False], [True, True, False]])


@pytest.fixture(scope="module")
def prior_policy():
    repo = ROOT.parent / "stable-worldmodel"
    source = subprocess.check_output(["git", "show", "64973bcd:stable_worldmodel/policy.py"], cwd=repo)
    namespace = vars(policies).copy()
    exec(compile(source, "<before sequential goals>", "exec"), namespace)
    return namespace["GPCPolicy"]


@pytest.mark.parametrize("rank,opt", [(False, False), (True, False), (False, True), (True, True)])
def test_fixed_seed_before_sequential(prior_policy, rank, opt):
    cfg = {"rank": {"enabled": rank}, "opt": {"enabled": opt, "num_steps": 1}}

    def trace(cls):
        dp, wm = components()
        policy = make(cls, dp, wm, cfg)
        torch.manual_seed(154)
        chunk = policy.get_action_chunk(info())
        values = [torch.from_numpy(chunk), dp.actions, policy.best_idx, torch.get_rng_state()]
        if opt:
            values.extend(policy.opt_trace.values())
        return [v.detach().cpu().numpy().tobytes() for v in values]

    assert trace(prior_policy) == trace(policies.GPCPolicy)


def test_offline_no_threshold_and_independent_wrist_check(tmp_path):
    cfg = settings(tmp_path)
    cfg.sequential_goals.weights.intermediate = dict(lambda_overhead=1., lambda_wrist=0., lambda_prop=1.)
    dp, wm = components()
    wm.overhead_projector = torch.nn.Linear(3, 3)
    wm.wrist_projector = torch.nn.Linear(3, 3)
    for threshold in (None, 0):
        cfg.sequential_goals.wrist_threshold = threshold
        policy = make(policies.GPCPolicy, dp, wm, cfg)
        start_sequential_episode(policy, cfg.sequential_goals)
        obs = info()
        obs["step_idx"] = np.array([[9]])
        obs["wrist_pixels"].fill(10)
        policy.get_action_chunk(obs)
        assert policy.sequential.measurements == [(9, "intermediate" if threshold is None else "final", 0.)]


def test_control_loop_interrupts_chunk_and_saves_stage_costs(tmp_path):
    from test_gripper_reinforcement import Clock, FakeEnv, namespace

    cfg = settings(tmp_path)
    cfg.visualization_enabled = True
    cfg.sequential_goals.wrist_threshold = 1e-6
    wrist = cfg.sequential_goals.goals.left.intermediate.goal_wrist_image_path
    cv2.imwrite(wrist, np.full((16, 16, 3), 11, np.uint8))
    dp, wm = components()
    wm.overhead_projector = torch.nn.Linear(3, 3)
    # The wrist projector has explicit, known output boundaries and preserves RGB.
    wm.wrist_projector = torch.nn.Linear(3, 3, bias=False)
    with torch.no_grad():
        wm.wrist_projector.weight.copy_(torch.eye(3))
    policy = make(policies.GPCPolicy, dp, wm, cfg)
    dp.process = policy.process
    robot = dict(max_steps=3, dp_execute_steps=3, control_hz=10, non_interactive=True,
                 gripper=dict(open_position=84., closed_position=0.))
    config = OmegaConf.create(dict(gpc=cfg, plan_config=dict(action_space="cartesian"),
                                   eval=dict(real_robot=robot)))
    ns = namespace(Clock())
    ns.update(__file__=str(ROOT / "eval_real_robot.py"), Path=Path)
    ns["swm"].policy.GPCPolicy = type(policy)
    ns["_run_xarm_task_with_env"](config, policy, {"proprio": None, "goal_proprio": None}, tmp_path, FakeEnv())
    with h5py.File(tmp_path / "rollout.h5") as archive:
        seq = archive["sequential_goals"]
        assert seq["active_goal"].asstr()[:].tolist() == ["intermediate", "final", "final"]
        np.testing.assert_array_equal(seq["evaluation_step"], [0, 1])
    with np.load(tmp_path / "gpc/data/candidates.npz") as archive:
        assert archive["record_0000_lambda_overhead"] == 0
        assert archive["record_0001_lambda_overhead"] == 1
        assert archive["record_0001_active_goal"] == "final"


@pytest.mark.parametrize("mode", ["final_goal", "subgoal"])
def test_jepa_proposals_and_legacy_goal_traces(prior_policy, synthetic, tmp_path, mode):
    from stable_worldmodel.subgoal import SubgoalMLP

    dp = proposal("jepa", synthetic)
    _, wm = components()
    wm.overhead_projector = torch.nn.Linear(3, 3)
    wm.wrist_projector = torch.nn.Linear(3, 3)
    path = tmp_path / "subgoal.pt"
    torch.save(SubgoalMLP(8, 4).checkpoint(), path)
    history = {key: np.zeros((1, dp.obs_horizon, 16, 16, 3), np.uint8)
               for key in ("pixels", "wrist_pixels")}
    history["proprio"] = np.ones((1, dp.obs_horizon, 8), np.float32)

    def trace(cls):
        policy = make(cls, dp, wm, dict(goal_mode=mode, subgoal_checkpoint=path))
        torch.manual_seed(457)
        with patch.object(policy, "reward_fn", wraps=policy.reward_fn) as reward:
            chunk = policy.get_action_chunk(info(), dp_info_dict=history)
            output, observation = reward.call_args.args
            arrays = [output["predicted_emb"], output["goal_emb"], reward(output, observation),
                      policy.selected_candidate_index, torch.from_numpy(chunk), torch.get_rng_state()]
            return [a.cpu().numpy().tobytes() for a in arrays]

    assert trace(prior_policy) == trace(policies.GPCPolicy)
