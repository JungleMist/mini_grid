"""Export verified K=1 and K=4 DoorKey evaluation replays as PNG sequences."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import gymnasium as gym
from PIL import Image, ImageDraw, ImageFont
import torch

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from src.algorithms import load_model
from src.environments import ENV_IDS, diagnostic_state, make_env
from src.evaluate import evaluate_policy
from src.experiment import load_config, write_json


def verify_replay(experiment, training_seed, env_id, episode_seed):
    run = Path(experiment) / f"seed_{training_seed}"
    checkpoint = ROOT / "checkpoints" / run / "final.zip"
    run_dir = ROOT / "results" / run
    evidence = run_dir / "test" / "final"
    summary = json.loads((evidence / "summary.json").read_text())
    model_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if model_hash != summary["model_sha256"]:
        raise ValueError(f"{run}: checkpoint hash differs from final evaluation")

    trajectory_path = evidence / f"{env_id}_trajectories.json"
    recorded = next(
        (row for row in json.loads(trajectory_path.read_text())
         if row["episode_seed"] == episode_seed),
        None,
    )
    if recorded is None:
        raise ValueError(f"{run}: episode seed {episode_seed} absent from {trajectory_path.name}")

    config = load_config(run_dir / "config.yaml")
    torch.set_num_threads(config["torch_threads"])
    model = load_model(checkpoint, config, device="cpu")
    env = make_env(env_id, frame_stack=config["frame_stack"], record_diagnostics=True)
    try:
        actual, = evaluate_policy(model, env, [episode_seed], include_trajectories=True)
    finally:
        env.close()
    for key in ("steps", "success", "terminated", "truncated",
                "initial_grid", "initial_state", "trajectory"):
        if actual[key] != recorded[key]:
            raise ValueError(f"{run}: replay differs from recorded {key}")
    if not math.isclose(actual["return"], recorded["return"], abs_tol=1e-6):
        raise ValueError(f"{run}: replay return differs from the final evaluation")

    return {
        **actual,
        "experiment": experiment,
        "training_seed": training_seed,
        "frame_stack": config["frame_stack"],
        "checkpoint": str(checkpoint.relative_to(ROOT)),
        "checkpoint_sha256": model_hash,
        "trajectory_source": str(trajectory_path.relative_to(ROOT)),
    }


def render_frames(env_id, case, destination):
    destination.mkdir()
    # The policy has already selected every action with its usual observation wrapper.
    # A raw environment lets us render the terminal state before any automatic reset.
    env = gym.make(env_id, render_mode="rgb_array", tile_size=64, highlight=False)
    try:
        env.reset(seed=case["episode_seed"])
        base = env.unwrapped
        if (base.grid.encode().tolist() != case["initial_grid"]
                or diagnostic_state(base) != case["initial_state"]):
            raise ValueError(f"{case['experiment']}: render reset differs from policy replay")
        Image.fromarray(env.render()).save(destination / "frame_0000.png")
        for step, entry in enumerate(case["trajectory"], start=1):
            _, _, terminated, truncated, _ = env.step(entry["action"])
            final = step == case["steps"]
            if (diagnostic_state(base) != entry["state_after"]
                    or terminated != (final and case["terminated"])
                    or truncated != (final and case["truncated"])):
                raise ValueError(f"{case['experiment']}: render differs at step {step}")
            Image.fromarray(env.render()).save(destination / f"frame_{step:04d}.png")
    finally:
        env.close()


def render_preview(cases, directory):
    final_paths = [
        directory / case["experiment"] / f"frame_{case['steps']:04d}.png"
        for case in cases
    ]
    with Image.open(final_paths[0]) as frame:
        width, height = frame.size
    preview = Image.new("RGB", (2 * width + 72, height + 140), "#111827")
    draw = ImageDraw.Draw(preview)
    title = ImageFont.load_default(size=28)
    label = ImageFont.load_default(size=22)
    draw.text((24, 18), "MiniGrid DoorKey | Final frames", font=title, fill="white")
    draw.text((24, 55), f"Full-map view | Shared episode seed {cases[0]['episode_seed']}",
              font=label, fill="#cbd5e1")
    for x, case, path in zip((24, width + 48), cases, final_paths):
        with Image.open(path) as frame:
            preview.paste(frame, (x, 92))
        outcome = "Reached goal" if case["success"] else "Timed out"
        draw.text((x, height + 100),
                  f"K={case['frame_stack']} PPO | {outcome} | {case['steps']} steps",
                  font=label, fill="white")
    preview.save(directory / "preview.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--training-seed", type=int, default=0)
    parser.add_argument("--episode-seed", type=int, default=20000)
    parser.add_argument("--env-id", choices=ENV_IDS, default=ENV_IDS[1])
    args = parser.parse_args()
    output = args.output_dir
    if output.exists():
        parser.error(f"output already exists: {output}")
    cases = [
        verify_replay(experiment, args.training_seed, args.env_id, args.episode_seed)
        for experiment in ("baseline", "improved")
    ]
    if any(cases[0][key] != cases[1][key] for key in ("initial_grid", "initial_state")):
        raise ValueError("Paired replay did not start from the same layout and agent state")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".door_key_", dir=output.parent) as staging:
        rendered = Path(staging) / "rendered"
        rendered.mkdir()
        for case in cases:
            render_frames(args.env_id, case, rendered / case["experiment"])
        render_preview(cases, rendered)
        write_json(rendered / "manifest.json", {
            "env_id": args.env_id,
            "view": "full map for viewers",
            "frame_numbering": "frame_0000 is reset. Frame N follows action N.",
            "episodes": cases,
        })
        output.mkdir(exist_ok=False)
        rendered.replace(output)
    for case in cases:
        print(f"{case['experiment']}: {case['steps'] + 1} frames, success={case['success']}")
    print(output.resolve())


if __name__ == "__main__":
    main()
