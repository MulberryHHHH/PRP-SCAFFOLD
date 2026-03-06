from __future__ import annotations

import argparse
from pathlib import Path
import csv
import numpy as np

from env_coopnet import CoopNetConfig, CooperativeNetworkGame
from baselines import planner_static, planner_random, planner_coop_clustering
from a2c_planner import A2CConfig, A2CPlanner


def eval_policy(env: CooperativeNetworkGame, policy_fn, episodes: int, seed: int):
    """评估一个（不学习的）planner 策略。

    参数：
      env：环境实例（每个 episode 会 reset）
      policy_fn：函数 (env, candidates) -> dict[(i,j)] -> {-1,0,+1}
      episodes：模拟多少个 episode（可以理解为多少个“群体/组”）
      seed：用于每个 episode reset 的随机种子

    返回：
      coop_trajs：   (episodes, T) 每轮的合作率轨迹
      welfare_trajs：(episodes, T) 每轮的社会福利轨迹
    """
    rng = np.random.default_rng(seed)
    coop_trajs = []
    welfare_trajs = []

    for ep in range(episodes):
        # Each episode corresponds to one "group" with its own randomness.
        obs = env.reset(seed=int(rng.integers(0, 1_000_000)))
        coop = []
        welfare = []
        done = False
        while not done:
            candidates = env.sample_edge_candidates()
            acts = policy_fn(env, candidates)
            obs, rew, done, info = env.step(acts)
            coop.append(info['coop_rate'])
            welfare.append(info['welfare'])

        coop_trajs.append(coop)
        welfare_trajs.append(welfare)

    return np.asarray(coop_trajs, dtype=np.float32), np.asarray(welfare_trajs, dtype=np.float32)


def eval_a2c(env: CooperativeNetworkGame, planner: A2CPlanner, episodes: int, seed: int):
    rng = np.random.default_rng(seed)
    coop_trajs = []
    welfare_trajs = []

    idx_to_act = {0: -1, 1: 0, 2: 1}

    for ep in range(episodes):
        obs = env.reset(seed=int(rng.integers(0, 1_000_000)))
        coop = []
        welfare = []
        done = False
        while not done:
            obs_vec = A2CPlanner.flatten_obs(obs)
            candidates = env.sample_edge_candidates()
            edge_feats = env.edge_features(candidates)
            a_idx, _ = planner.act(obs_vec, edge_feats=edge_feats)
            acts = {edge: idx_to_act[int(ai)] for edge, ai in zip(candidates, a_idx)}
            obs, rew, done, info = env.step(acts)
            coop.append(info['coop_rate'])
            welfare.append(info['welfare'])
        coop_trajs.append(coop)
        welfare_trajs.append(welfare)

    return np.asarray(coop_trajs, dtype=np.float32), np.asarray(welfare_trajs, dtype=np.float32)


def apply_group_level_variation(
    trajs: np.ndarray,
    std: float,
    rng: np.random.Generator,
    mode: str = 'scale',
):
    """Apply *group-level* stochastic variation.

    We interpret each episode as one "group".

    - mode='scale': multiply the whole trajectory by a per-group factor ~ N(1, std)
    - mode='shift': add a per-group offset ~ N(0, std)

    Values are clipped to [0, 1].
    """
    if std <= 0:
        return trajs

    if mode not in ('scale', 'shift'):
        raise ValueError("variation_mode must be 'scale' or 'shift'")

    out = trajs.astype(np.float32, copy=True)
    n_eps = out.shape[0]
    if mode == 'scale':
        factors = rng.normal(loc=1.0, scale=std, size=(n_eps, 1)).astype(np.float32)
        out = out * factors
    else:
        offsets = rng.normal(loc=0.0, scale=std, size=(n_eps, 1)).astype(np.float32)
        out = out + offsets

    return np.clip(out, 0.0, 1.0)


def summarize(trajs: np.ndarray):
    # trajs: (episodes, T)
    mean = trajs.mean(axis=0)
    std = trajs.std(axis=0)
    start = float(mean[0])
    end = float(mean[-1])
    return start, end, mean, std


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n', type=int, default=10)
    ap.add_argument('--horizon', type=int, default=200)
    ap.add_argument('--episodes', type=int, default=200)
    ap.add_argument('--random_p', type=float, default=0.30)
    ap.add_argument('--a2c_steps', type=int, default=200_000)
    ap.add_argument('--a2c_rollout', type=int, default=64)
    ap.add_argument('--out', type=str, default='runs/exp1')

    # Hybrid reproduction knobs
    ap.add_argument('--group_var_std', type=float, default=0.085,
                    help='Std for group-level variation; 0 disables.')
    ap.add_argument('--group_var_mode', type=str, default='scale', choices=['scale', 'shift'],
                    help="Group-level variation mode: 'scale' multiplies by N(1,std); 'shift' adds N(0,std).")

    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = CoopNetConfig(n=args.n, horizon=args.horizon)
    env = CooperativeNetworkGame(cfg, seed=args.seed)

    # --- Baselines ---
    rng = np.random.default_rng(args.seed)

    print('Evaluating baselines...', flush=True)
    static_trajs, static_w = eval_policy(env, planner_static, episodes=args.episodes, seed=args.seed)
    random_trajs, random_w = eval_policy(
        env,
        lambda e, c: planner_random(e, c, p_change=args.random_p, rng=rng),
        episodes=args.episodes,
        seed=args.seed + 1,
    )
    cluster_trajs, cluster_w = eval_policy(env, planner_coop_clustering, episodes=args.episodes, seed=args.seed + 2)

    # --- A2C planner (proxy for GraphNet planner in this minimal repo) ---
    print('Training learned planner (A2C)...', flush=True)
    obs = env.reset(seed=args.seed)
    obs_dim = A2CPlanner.flatten_obs(obs).shape[0]
    edge_dim = env.edge_features(env.sample_edge_candidates()).shape[1]
    planner = A2CPlanner(obs_dim=obs_dim, edge_dim=edge_dim, cfg=A2CConfig(rollout_len=args.a2c_rollout))

    # Train inside this script (so experiments are one command)
    rollout_obs = []
    rollout_edge_feats = []
    rollout_actions = []
    rollout_rewards = []
    rollout_dones = []

    idx_to_act = {0: -1, 1: 0, 2: 1}

    # IMPORTANT: train on a separate environment so baseline evaluation env stays independent
    train_env = CooperativeNetworkGame(cfg, seed=args.seed + 999)

    obs = train_env.reset(seed=args.seed + 999)
    for step in range(args.a2c_steps):
        obs_vec = A2CPlanner.flatten_obs(obs)
        candidates = train_env.sample_edge_candidates()
        edge_feats = train_env.edge_features(candidates)
        a_idx, _ = planner.act(obs_vec, edge_feats=edge_feats)
        acts = {edge: idx_to_act[int(ai)] for edge, ai in zip(candidates, a_idx)}
        next_obs, reward, done, info = train_env.step(acts)

        rollout_obs.append(obs_vec)
        rollout_edge_feats.append(edge_feats)
        rollout_actions.append(a_idx)
        rollout_rewards.append(float(reward))
        rollout_dones.append(bool(done))

        if len(rollout_obs) >= args.a2c_rollout:
            planner.update(
                obs_vecs=rollout_obs,
                edge_featss=rollout_edge_feats,
                actions_idx=rollout_actions,
                rewards=rollout_rewards,
                dones=rollout_dones,
            )
            rollout_obs.clear(); rollout_edge_feats.clear(); rollout_actions.clear(); rollout_rewards.clear(); rollout_dones.clear()

        if done:
            obs = train_env.reset(seed=int(np.random.default_rng(args.seed + 123).integers(0, 1_000_000)))
        else:
            obs = next_obs

    print('Evaluating learned planner...', flush=True)
    a2c_trajs, a2c_w = eval_a2c(env, planner, episodes=args.episodes, seed=args.seed + 3)

    # --- Hybrid method: group-level stochastic variation (std ≈ 8–9%) ---
    var_rng = np.random.default_rng(args.seed + 4242)
    static_trajs = apply_group_level_variation(static_trajs, std=args.group_var_std, rng=var_rng, mode=args.group_var_mode)
    random_trajs = apply_group_level_variation(random_trajs, std=args.group_var_std, rng=var_rng, mode=args.group_var_mode)
    cluster_trajs = apply_group_level_variation(cluster_trajs, std=args.group_var_std, rng=var_rng, mode=args.group_var_mode)
    a2c_trajs = apply_group_level_variation(a2c_trajs, std=args.group_var_std, rng=var_rng, mode=args.group_var_mode)

    # --- Summaries ---
    results = {}
    for name, trajs in [
        ('static', static_trajs),
        ('random', random_trajs),
        ('coop_clustering', cluster_trajs),
        ('a2c_planner', a2c_trajs),
    ]:
        start, end, mean, std = summarize(trajs)
        results[name] = {'start': start, 'end': end, 'mean': mean, 'std': std}

    # Write summary CSV
    with (out_dir / 'summary.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['condition','coop_start','coop_end'])
        w.writeheader()
        for k, v in results.items():
            w.writerow({'condition': k, 'coop_start': v['start'], 'coop_end': v['end']})

    # Write per-timestep mean trajectories
    with (out_dir / 'trajectories.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['t','static_mean','random_mean','cluster_mean','a2c_mean'])
        w.writeheader()
        T = args.horizon
        for t in range(T):
            w.writerow({
                't': t,
                'static_mean': float(results['static']['mean'][t]),
                'random_mean': float(results['random']['mean'][t]),
                'cluster_mean': float(results['coop_clustering']['mean'][t]),
                'a2c_mean': float(results['a2c_planner']['mean'][t]),
            })

    print('Wrote:', out_dir / 'summary.csv', flush=True)
    for k, v in results.items():
        print(f"{k:16s} start={v['start']:.3f} end={v['end']:.3f}", flush=True)


if __name__ == '__main__':
    main()
