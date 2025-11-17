from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import textwrap
import time
from collections.abc import Mapping
from dataclasses import dataclass, field, is_dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
import openai
from stable_baselines3 import SAC
from stable_baselines3.common.utils import set_random_seed
# from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.evaluation import evaluate_policy


# custom import
from reward_generation import ZeroShotGenerator

# ---------------------------------------------------------------------------
# MetaWorld import handling
# ---------------------------------------------------------------------------


sys.path.insert(0, '/home/yingyue/scratch/LLMR/Metaworld')
import metaworld  # noqa: F401
from metaworld.env_dict import ALL_V3_ENVIRONMENTS


# ---------------------------------------------------------------------------
# Configuration defaults
# ---------------------------------------------------------------------------
instruction_mapping = {
    "window-open-v3": "Push and open a sliding window by its handle.",
    "window-close-v3": "Push and close a sliding window by its handle.",
    "door-close-v3": "Close a door with a revolving joint by pushing door's handle.",
    "drawer-open-v3": "Open a drawer by its handle.",
    "drawer-close-v3": "Close a drawer by its handle.",
    "door-unlock-v3": "Unlock the door by rotating the lock counter-clockwise.",
    "sweep-into-v3": " Sweep a puck from the initial position into a hole.",
    "button-press-v3": "Press a button in y coordination.",
    "handle-press-v3": "Press a handle down.",
    "handle-press-side-v3": "Press a handle down sideways.",
}

mapping_dicts = {
    "self.robot.ee_position": "obs[:3]",
    "self.robot.gripper_openness": "obs[3]",
    "self.obj1.position": "obs[4:7]",
    "self.obj1.quaternion": "obs[7:11]",
    "self.obj2.position": "obs[11:14]",
    "self.obj2.quaternion": "obs[14:18]",
    "self.goal_position": "self.env._get_pos_goal()",
}


@dataclass
class EnvConfig:
    env_id: str = "window-open-v3"
    description: str = (
        "Push and open a sliding window by its handle."
    )
    max_episode_steps: int = 500
    render_mode: Optional[str] = None
    context_rollouts: int = 2
    context_steps: int = 10
    train_num: int = 8
    seed: int = 12345


@dataclass
class TrainConfig:
    total_timesteps: int = 100_000
    num_envs: int = 1
    seed: int = 42
    policy: str = "MlpPolicy"
    batch_size: int = 256
    learning_rate: float = 3e-4
    gamma: float = 0.99
    tau: float = 0.005
    gradient_steps: int = -1
    learning_starts: int = 1000
    log_interval: int = 1000
    train_num: int = 8


@dataclass
class EvalConfig:
    n_episodes: int = 5
    deterministic: bool = True
    seed: int = 123


@dataclass
class LLMConfig:
    model: str = "gpt-4"
    temperature: float = 1.0
    request_batch_size: int = 2
    max_attempts: int = 5
    max_tokens: int = 1200


@dataclass
class ExperimentConfig:
    iterations: int = 2
    samples_per_iteration: int = 2
    output_dir: str = "metaworld_eureka_outputs"
    seed: int = 42


@dataclass
class Config:
    env: EnvConfig = field(default_factory=EnvConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    log_level: str = "INFO"


# ---------------------------------------------------------------------------
# Utility wrappers for MetaWorld environments
# ---------------------------------------------------------------------------


class ContinuousTaskWrapper(gym.Wrapper):
    """Cap the maximum episode length while preserving termination signals."""

    def __init__(self, env, max_episode_steps: int) -> None:
        super().__init__(env)
        self._elapsed_steps = 0
        self.pre_obs = None
        self._max_episode_steps = max_episode_steps

    def reset(self):
        self._elapsed_steps = 0
        self.pre_obs = super().reset()
        return self.pre_obs
    
    def compute_dense_reward(self, action, obs):
        assert (0)

    def step(self, action):
        ob, rew, done, info = super().step(action)
        if args.reward_path is not None:
            rew = self.compute_dense_reward(action, ob)  # TODO: uncomment this line
        self._elapsed_steps += 1
        if self._elapsed_steps >= self._max_episode_steps:
            done = True
            info["TimeLimit.truncated"] = True
        else:
            done = False
            info["TimeLimit.truncated"] = False
        return ob, rew, done, info


class SuccessInfoWrapper(gym.Wrapper):
    """Normalize success information across different MetaWorld releases."""

    def step(self, action: np.ndarray) -> Any:
        result = self.env.step(action)
        if len(result) == 5:
            obs, reward, terminated, truncated, info = result
        else:
            obs, reward, done, info = result
            terminated = done
            truncated = False

        info = dict(info)
        success = bool(info.get("success", False))
        info["is_success"] = success
        if success:
            terminated = True

        if len(result) == 5:
            return obs, reward, terminated, truncated, info

        done = terminated or truncated
        return obs, reward, done, info


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="[%(asctime)s] %(levelname)s - %(message)s",
    )


def ensure_openai_key() -> None:
    if not openai.api_key:
        openai.api_key = os.getenv("OPENAI_API_KEY")
    if not openai.api_key:
        raise RuntimeError(
            "OpenAI API key not found. Please set the OPENAI_API_KEY environment variable."
        )


def summarize_box(space: gym.spaces.Box) -> str:
    low = np.nan_to_num(space.low, nan=0.0, neginf=-1e6, posinf=1e6)
    high = np.nan_to_num(space.high, nan=0.0, neginf=-1e6, posinf=1e6)
    low_min, low_max = float(np.min(low)), float(np.max(low))
    high_min, high_max = float(np.min(high)), float(np.max(high))
    return (
        f"Box(shape={tuple(space.shape)}, low∈[{low_min:.2f}, {low_max:.2f}], "
        f"high∈[{high_min:.2f}, {high_max:.2f}], dtype={space.dtype})"
    )


def format_samples(samples: List[np.ndarray], max_items: int = 5) -> str:
    if not samples:
        return "None"
    trimmed = samples[:max_items]
    lines = []
    for sample in trimmed:
        arr = np.array(sample).astype(float)
        arr = np.round(arr, 3)
        lines.append(json.dumps(arr.tolist()))
    if len(samples) > max_items:
        lines.append("...")
    return "\n".join(lines)


# def gather_env_context(cfg: EnvConfig) -> Dict[str, Any]:
#     if cfg.env_id not in ALL_V3_ENVIRONMENTS:
#         raise ValueError(
#             f"Unknown MetaWorld environment '{cfg.env_id}'. "
#             f"Available keys: {sorted(list(ALL_V3_ENVIRONMENTS.keys()))}"
#         )

#     env_fn = make_metaworld_env(
#         cfg.env_id,
#         max_episode_steps=cfg.max_episode_steps,
#     )
#     env = env_fn()

#     try:
#         reset_result = env.reset(seed=cfg.seed)
#     except TypeError:
#         if hasattr(env, "seed"):
#             env.seed(cfg.seed)
#         reset_result = env.reset()

#     if isinstance(reset_result, tuple):
#         obs, info = reset_result
#     else:
#         obs, info = reset_result, {}

#     observation_space = env.observation_space
#     action_space = env.action_space

#     if isinstance(info, dict):
#         info_keys: set[str] = set(info.keys())
#     else:
#         info_keys = set()

#     observation_samples: List[np.ndarray] = []
#     action_samples: List[np.ndarray] = []
#     for rollout_idx in range(cfg.context_rollouts):
#         result = env.reset()
#         if isinstance(result, tuple):
#             obs, info = result
#         else:
#             obs, info = result, {}
#         observation_samples.append(np.array(obs))

#         if isinstance(info, dict):
#             info_keys.update(info.keys())

#         for step_idx in range(cfg.context_steps):
#             action = action_space.sample()
#             action_samples.append(np.array(action))
#             result = env.step(action)
#             if len(result) == 5:
#                 obs, reward, terminated, truncated, info = result
#                 done = terminated or truncated
#             else:
#                 obs, reward, done, info = result
#             observation_samples.append(np.array(obs))
#             if isinstance(info, dict):
#                 info_keys.update(info.keys())
#             if done:
#                 break

#     env.close()

#     return {
#         "observation_space": summarize_box(observation_space) if isinstance(observation_space, gym.spaces.Box) else str(observation_space),
#         "action_space": summarize_box(action_space) if isinstance(action_space, gym.spaces.Box) else str(action_space),
#         "observation_samples": format_samples(observation_samples),
#         "action_samples": format_samples(action_samples),
#         "info_keys": sorted(list(info_keys)),
#     }


def make_metaworld_env(
    env_id: str,
    max_episode_steps: int,
    # reward_fn: Optional[Callable[..., Any]],
    # # seed: Optional[int] = None,
    record_dir: str = None
) -> gym.Env:
    def _init() -> gym.Env:
        try:
            # Try gymnasium API first (for newer MetaWorld versions)
            env = gym.make(f"Meta-World/MT1", env_name=env_id)
        except:
            env_cls = ALL_V3_ENVIRONMENTS[env_id]
            env = env_cls()
            env._freeze_rand_vec = False
            env._set_task_called = True

            # env = NormalizedBoxEnv(env)

            if max_episode_steps is not None:
                env = ContinuousTaskWrapper(env, max_episode_steps)
            if record_dir is not None:
                env = ContinuousTaskWrapper(env, env.max_path_length)
                env = SuccessInfoWrapper(env)
        return env

    return _init


# ---------------------------------------------------------------------------
# LLM prompting utilities
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = textwrap.dedent(
    """
    You are an expert in robotics, reinforcement learning and code generation.
We are going to use a robot arm to complete given tasks. The action space of the robot is a normalized `Box(-1, 1, (4,), float32)`.

Now I want you to help me write a reward function of reinforcement learning.
Typically, the reward function of a manipulation task is consisted of these following parts (some part is optional, so only include it if really necessary):
1. the distance between robot's gripper and our target object
2. difference between current state of object and its goal state
3. regularization of the robot's action
...

class BaseEnv(gym.env):
    self.robot : Robot # the robot in the environment
    self.obj1 : RigidObject # the first object in the environment
    self.obj2 : RigidObject # the second object in the environment, **if any**
    self.goal_position : np.ndarray[(3,)] # indicate the 3D position of the goal

class Robot:
    self.ee_position : np.ndarray[(3,)] # indicate the 3D position of the end-effector
    self.gripper_openness : float # a normalized measurement of how open the gripper is, range in [-1, 1]

class RigidObject:
    self.position : np.ndarray[(3,)] # indicate the 3D position of the rigid object
    self.quaternion : np.ndarray[(4,)] # indicate the quaternion of the rigid object

You are allowed to use any existing python package if applicable. But only use these packages when it's really necessary.

I want it to fulfill the following task: {instruction}
1. Please think step by step and tell me what does this task mean;
2. Then write a function that format as `def compute_dense_reward(self, action, obs) -> float` and returns the reward. Just the function body is fine.
3. Do not invent any variable or attribute that is not given.
4. When you writing code, you can also add some comments as your thought.
    """
).strip()



def call_openai_chat(cfg: Config, messages: List[Dict[str, str]]) -> List[str]:
    completions: List[str] = []
    total_required = cfg.experiment.samples_per_iteration
    batch_size = max(1, cfg.llm.request_batch_size)

    while len(completions) < total_required:
        remaining = total_required - len(completions)
        n = min(batch_size, remaining)

        last_exception: Optional[Exception] = None
        for attempt in range(cfg.llm.max_attempts):
            try:
                response = openai.ChatCompletion.create(
                    model=cfg.llm.model,
                    messages=messages,
                    temperature=cfg.llm.temperature,
                    n=n,
                    max_tokens=cfg.llm.max_tokens,
                )
                completions.extend(choice["message"]["content"] for choice in response["choices"])
                break
            except Exception as exc:  # pragma: no cover - network errors
                last_exception = exc
                wait_time = min(30.0, 2.0 ** attempt)
                logging.warning(
                    "OpenAI request failed (attempt %d/%d): %s. Retrying in %.1fs.",
                    attempt + 1,
                    cfg.llm.max_attempts,
                    exc,
                    wait_time,
                )
                time.sleep(wait_time)

        if last_exception and len(completions) < total_required:
            raise RuntimeError("Failed to obtain responses from OpenAI.") from last_exception

    return completions[:total_required]


CODE_EXTRACTION_PATTERNS = [
    r"```python(.*?)```",
    r"```(.*?)```",
    r"::::python(.*?)::::",
]


def extract_code_block(text: str) -> str:
    for pattern in CODE_EXTRACTION_PATTERNS:
        match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()
    return text.strip()


def trim_to_function(code: str) -> str:
    lines = code.splitlines()
    for idx, line in enumerate(lines):
        if line.strip().startswith("def "):
            return "\n".join(lines[idx:]).strip()
    return code.strip()


# ---------------------------------------------------------------------------
# Training and evaluation pipeline
# ---------------------------------------------------------------------------


# def build_vec_env(cfg: Config, reward_fn: Callable[..., Any]):
#     def make_env_fn() -> Callable[[], gym.Env]:
#         def _init() -> gym.Env:
#             # seed = cfg.train.seed + rank if cfg.train.seed is not None else None
#             ContinuousTaskWrapper.compute_dense_reward = reward_fn
#             env = SubprocVecEnv([make_metaworld_env(cfg.env.env_id, max_episode_steps=cfg.env.max_episode_steps) for i in range(cfg.train.train_num)])
#             env = VecMonitor(env)
#             env.seed(cfg.train.seed)
#             obs = env.reset()
#             return env
        
#         return _init

#     env_fns = [make_env_fn(i) for i in range(cfg.train.num_envs)]
#     return env_fns



def make_env(env_id, max_episode_steps: int = None, record_dir: str = None):
    def _init() -> gym.Env:
        try:
            # Try gymnasium API first (for newer MetaWorld versions)
            env = gym.make(f"Meta-World/MT1", env_name=env_id)
        except:
            env_cls = ALL_V3_ENVIRONMENTS[env_id]
            env = env_cls()
            env._freeze_rand_vec = False
            env._set_task_called = True

            # env = NormalizedBoxEnv(env)

            if max_episode_steps is not None:
                env = ContinuousTaskWrapper(env, max_episode_steps)
            if record_dir is not None:
                env = ContinuousTaskWrapper(env, env.max_path_length)
                env = SuccessInfoWrapper(env)
        return env

    return _init


def evaluate_policy_runs(
    cfg: Config,
    reward_fn: Callable[..., Any],
    model: SAC,
    output_dir: Path,
) -> Dict[str, Any]:
    stats: List[Dict[str, Any]] = []
    rewards: List[float] = []
    lengths: List[int] = []
    success_count = 0

    ContinuousTaskWrapper.compute_dense_reward = new_function

    eval_env = make_metaworld_env(
        cfg.env.env_id,
        max_episode_steps=cfg.env.max_episode_steps,
    )

    for episode_idx in range(cfg.eval.n_episodes):
        result = eval_env.reset()
        obs, info = (result if isinstance(result, tuple) else (result, {}))
        done = False
        truncated = False
        ep_reward = 0.0
        ep_len = 0
        success = False

        while not done and not truncated:
            action, _ = model.predict(np.array(obs), deterministic=cfg.eval.deterministic)
            step_result = eval_env.step(action)

            if len(step_result) == 5:
                obs, reward, terminated, truncated, info = step_result
                done = terminated or truncated
            else:
                obs, reward, done, info = step_result
                truncated = False

            ep_reward += float(reward)
            ep_len += 1
            success = success or bool(info.get("is_success", False))

        rewards.append(ep_reward)
        lengths.append(ep_len)
        if success:
            success_count += 1

        stats.append(
            {
                "episode_reward": ep_reward,
                "episode_length": ep_len,
                "success": success,
                "final_info": info,
            }
        )

    eval_env.close()

    summary = {
        "mean_reward": float(np.mean(rewards)) if rewards else 0.0,
        "std_reward": float(np.std(rewards)) if rewards else 0.0,
        "mean_length": float(np.mean(lengths)) if lengths else 0.0,
        "std_length": float(np.std(lengths)) if lengths else 0.0,
        "success_rate": success_count / max(len(stats), 1),
        "episodes": stats,
    }

    with open(output_dir / "evaluation.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    return summary


def train_and_evaluate(cfg: Config, reward_fn: Callable[..., Any], run_dir: Path) -> Dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)

    vec_env = make_env(cfg, reward_fn)[0]
    set_random_seed(cfg.train.seed)

    model = SAC(
        policy=cfg.train.policy,
        env=vec_env,
        batch_size=cfg.train.batch_size,
        learning_rate=cfg.train.learning_rate,
        gamma=cfg.train.gamma,
        tau=cfg.train.tau,
        gradient_steps=cfg.train.gradient_steps,
        learning_starts=cfg.train.learning_starts,
        verbose=1,
        tensorboard_log=str(run_dir / "tensorboard"),
        seed=cfg.train.seed,
    )

    logging.info(
        "Training policy for %s timesteps (envs=%s).",
        cfg.train.total_timesteps,
        cfg.train.num_envs,
    )
    model.learn(total_timesteps=cfg.train.total_timesteps, log_interval=cfg.train.log_interval)
    # model.save(str(run_dir / "policy"))

    summary = evaluate_policy_runs(cfg, reward_fn, model, run_dir)
    vec_env.close()
    return summary


# ---------------------------------------------------------------------------
# Feedback construction
# ---------------------------------------------------------------------------


def summarize_metrics(summary: Dict[str, Any]) -> str:
    if summary.get("episodes"):
        best_episode = max(summary["episodes"], key=lambda ep: ep["episode_reward"])
        worst_episode = min(summary["episodes"], key=lambda ep: ep["episode_reward"])
    else:
        best_episode = worst_episode = None

    lines = [
        f"mean_reward: {summary.get('mean_reward', 0.0):.3f}",
        f"std_reward: {summary.get('std_reward', 0.0):.3f}",
        f"success_rate: {summary.get('success_rate', 0.0):.3f}",
        f"mean_length: {summary.get('mean_length', 0.0):.1f}",
    ]

    if best_episode:
        lines.append(
            f"best_episode_reward: {best_episode['episode_reward']:.3f} "
            f"(length={best_episode['episode_length']}, success={best_episode['success']})"
        )
    if worst_episode and worst_episode is not best_episode:
        lines.append(
            f"worst_episode_reward: {worst_episode['episode_reward']:.3f} "
            f"(length={worst_episode['episode_length']}, success={worst_episode['success']})"
        )

    return "\n".join(lines)


def build_feedback_message(summary: Dict[str, Any], error: Optional[str] = None) -> str:
    if error:
        return textwrap.dedent(
            f"""
            The previous reward function crashed during training or evaluation.
            Error message:
            {error}

            Please provide a revised reward function that avoids this issue.
            """
        ).strip()

    metrics_block = summarize_metrics(summary)

    guidance = ""
    if summary.get("success_rate", 0.0) < 0.2:
        guidance = (
            "Success rate remains low. Emphasize smoother shaping terms that drive the gripper "
            "toward the object and encourage completion cues."
        )
    elif summary.get("mean_reward", 0.0) < 0:
        guidance = "Rewards are often negative; consider adding positive shaping for progress."
    else:
        guidance = "Performance improved; try refining the terminal bonus or distance shaping."

    return textwrap.dedent(
        f"""
        Evaluation summary:
        {metrics_block}

        Guidance:
        {guidance}

        Please refine the reward function accordingly.
        """
    ).strip()

# ---------------------------------------------------------------------------
# Main Eureka loop
# ---------------------------------------------------------------------------


def _to_plain_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _to_plain_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_to_plain_value(v) for v in value)
    return value


def _apply_overrides(target: Any, overrides: Mapping[str, Any]) -> None:
    for key, value in overrides.items():
        if key in {"hydra", "defaults"}:
            continue
        if not hasattr(target, key):
            raise AttributeError(f"Unknown configuration field '{key}'.")

        current = getattr(target, key)
        if is_dataclass(current) and isinstance(value, Mapping):
            _apply_overrides(current, value)
        else:
            setattr(target, key, _to_plain_value(value))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Eureka MetaWorld pipeline.")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to a JSON file containing configuration overrides.",
    )
    parser.add_argument(
        "--config-json",
        type=str,
        default=None,
        help="Inline JSON string with configuration overrides.",
    )
    parser.add_argument(
        "--llm-model",
        type=str,
        default=None,
        help="Override the LLM model specified in the configuration.",
    )
    return parser.parse_args()


def _load_overrides_from_file(path: str) -> Mapping[str, Any]:
    with open(path, "r", encoding="utf-8") as fp:
        data = json.load(fp)
    if not isinstance(data, Mapping):
        raise TypeError(f"Configuration file '{path}' must contain a JSON object at the top level.")
    return data


def _load_overrides_from_string(raw_json: str) -> Mapping[str, Any]:
    data = json.loads(raw_json)
    if not isinstance(data, Mapping):
        raise TypeError("Inline JSON overrides must be a JSON object at the top level.")
    return data


def load_config(config_path: Optional[str], inline_json: Optional[str]) -> Config:
    config = Config()
    sources: List[Mapping[str, Any]] = []

    if config_path:
        sources.append(_load_overrides_from_file(config_path))
    else:
        env_config_path = os.getenv("EUREKA_CONFIG")
        if env_config_path:
            sources.append(_load_overrides_from_file(env_config_path))

    if inline_json:
        sources.append(_load_overrides_from_string(inline_json))

    for overrides in sources:
        _apply_overrides(config, overrides)

    return config


def main() -> None:
    args = parse_args()
    config = load_config(args.config, args.config_json)
    if args.llm_model:
        config.llm.model = args.llm_model

    setup_logging(config.log_level)
    ensure_openai_key()

    # code_generator = ZeroShotGenerator(SYSTEM_PROMPT, args.MODEL_NAME)
    # general_code, specific_code = code_generator.generate_code(instruction_mapping[args.TASK], mapping_dicts)

    output_root = Path(config.experiment.output_dir).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    logging.info("Output directory: %s", output_root)

    # env_context = gather_env_context(config.env)
    # messages: List[Dict[str, str]] = []

    best_overall: Optional[Dict[str, Any]] = None

    for iteration_idx in range(config.experiment.iterations):
        logging.info("=== Iteration %d/%d ===", iteration_idx + 1, config.experiment.iterations)
        iteration_dir = output_root / f"iteration_{iteration_idx:02d}"
        iteration_dir.mkdir(parents=True, exist_ok=True)

        code_generator = ZeroShotGenerator(SYSTEM_PROMPT, config.llm.model)
        general_code, specific_code = code_generator.generate_code(instruction_mapping[config.env.env_id], mapping_dicts)

        # responses = call_openai_chat(config, messages)
        # iteration_results: List[Dict[str, Any]] = []

        iteration_results: List[Dict[str, Any]] = []

        for sample_idx in range(config.experiment.samples_per_iteration):
            sample_dir = iteration_dir / f"sample_{sample_idx:02d}"
            sample_dir.mkdir(parents=True, exist_ok=True)

            # (sample_dir / "raw_response.txt").write_text(raw_response, encoding="utf-8")
            # logging.info("Processing sample %d/%d", sample_idx + 1, config.experiment.samples_per_iteration)

            try:
                # code_block = extract_code_block(raw_response)
                # reward_fn, sanitized_code = compile_reward_function(code_block)
                reward_fn = general_code
                (sample_dir / "reward.py").write_text(reward_fn + "\n", encoding="utf-8")
            except Exception as exc:
                logging.exception("Failed to compile reward function: %s", exc)
                feedback = build_feedback_message(summary={}, error=str(exc))
                iteration_results.append(
                    {
                        "success_rate": -1.0,
                        "mean_reward": -1.0,
                        "summary": {},
                        "feedback": feedback,
                        # "content": raw_response,
                    }
                )
                (sample_dir / "error.txt").write_text(str(exc), encoding="utf-8")
                continue

            print(reward_fn)
            try:
                summary = train_and_evaluate(config, reward_fn, sample_dir)
                feedback = build_feedback_message(summary)
            except Exception as exc:  # pragma: no cover - training failure diagnostics
                logging.exception("Training failed: %s", exc)
                summary = {"success_rate": -1.0, "mean_reward": -1.0, "episodes": []}
                feedback = build_feedback_message(summary, error=str(exc))
                (sample_dir / "error.txt").write_text(str(exc), encoding="utf-8")

            iteration_results.append(
                {
                    "success_rate": summary.get("success_rate", -1.0),
                    "mean_reward": summary.get("mean_reward", -1.0),
                    "summary": summary,
                    "feedback": feedback,
                    # "content": raw_response,
                }
            )
            # print(iteration_results)

            if (
                best_overall is None
                or summary.get("success_rate", -1.0) > best_overall["success_rate"]
                or (
                    summary.get("success_rate", -1.0) == best_overall["success_rate"]
                    and summary.get("mean_reward", -1.0) > best_overall["mean_reward"]
                )
            ):
                best_overall = iteration_results[-1] | {"iteration": iteration_idx, "sample": sample_idx}

        if not iteration_results:
            logging.warning("No valid samples were produced in iteration %d.", iteration_idx)
            continue

        best_iteration_sample = max(
            iteration_results,
            key=lambda item: (item["success_rate"], item["mean_reward"]),
        )

        # messages.append({"role": "assistant", "content": best_iteration_sample["content"]})
        # messages.append({"role": "user", "content": best_iteration_sample["feedback"]})
        # (iteration_dir / "messages.json").write_text(json.dumps(messages, indent=2), encoding="utf-8")

        logging.info(
            "Iteration %d best success rate: %.3f (mean reward %.3f)",
            iteration_idx,
            best_iteration_sample["success_rate"],
            best_iteration_sample["mean_reward"],
        )

    if best_overall:
        logging.info(
            "Best overall reward found at iteration %d sample %d with success rate %.3f.",
            best_overall.get("iteration"),
            best_overall.get("sample"),
            best_overall.get("success_rate"),
        )
    else:
        logging.warning("No successful reward functions discovered.")


if __name__ == "__main__":
    main()

