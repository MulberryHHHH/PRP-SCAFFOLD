from __future__ import annotations

import argparse
from pathlib import Path
import csv
import time
import numpy as np
from tqdm import tqdm

from env_coopnet import CoopNetConfig, CooperativeNetworkGame
from a2c_planner import A2CConfig, A2CPlanner


def main():
    """训练 A2C planner，并把训练过程指标写到 CSV。

    这是一个独立训练脚本（可选/偏 legacy）。
    与 `run_experiments.py` 的“一键跑四条件”不同，这个脚本只专注训练并记录 metrics。
    """

    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n', type=int, default=10)
    ap.add_argument('--horizon', type=int, default=200)
    ap.add_argument('--steps', type=int, default=200_000)
    ap.add_argument('--rollout', type=int, default=64)
    ap.add_argument('--out', type=str, default='runs/latest')
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)

    cfg = CoopNetConfig(n=args.n, horizon=args.horizon)
    env = CooperativeNetworkGame(cfg, seed=args.seed)

    obs = env.reset(seed=args.seed)
    obs0 = A2CPlanner.flatten_obs(obs)
    obs_dim = obs0.shape[0]
    edge_dim = env.edge_features(env.sample_edge_candidates()).shape[1]

    planner = A2CPlanner(obs_dim=obs_dim, edge_dim=edge_dim, cfg=A2CConfig(rollout_len=args.rollout))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / 'metrics.csv'

    with metrics_path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['step','episode','t','reward','welfare','coop_rate','num_edges','avg_degree','loss','policy_loss','value_loss'])
        w.writeheader()

        step = 0
        episode = 0
        ep_t = 0
        ep_return = 0.0

        rollout_obs = []
        rollout_edge_feats = []
        rollout_actions = []
        rollout_rewards = []
        rollout_dones = []

        pbar = tqdm(total=args.steps)
        last_log = time.time()

        while step < args.steps:
            obs_vec = A2CPlanner.flatten_obs(obs)
            candidates = env.sample_edge_candidates()
            edge_feats = env.edge_features(candidates)

            a_idx, value = planner.act(obs_vec, edge_feats=edge_feats)
            # map index -> {-1,0,+1}
            idx_to_act = {0: -1, 1: 0, 2: 1}
            planner_actions = {edge: idx_to_act[int(ai)] for edge, ai in zip(candidates, a_idx)}

            next_obs, reward, done, info = env.step(planner_actions)

            rollout_obs.append(obs_vec)
            rollout_edge_feats.append(edge_feats)
            rollout_actions.append(a_idx)
            rollout_rewards.append(float(reward))
            rollout_dones.append(bool(done))

            ep_return += float(reward)
            ep_t += 1

            # update
            if len(rollout_obs) >= args.rollout:
                stats = planner.update(
                    obs_vecs=rollout_obs,
                    edge_featss=rollout_edge_feats,
                    actions_idx=rollout_actions,
                    rewards=rollout_rewards,
                    dones=rollout_dones,
                )

                for _ in range(args.rollout):
                    w.writerow({
                        'step': step,
                        'episode': episode,
                        't': ep_t,
                        'reward': reward,
                        'welfare': info['welfare'],
                        'coop_rate': info['coop_rate'],
                        'num_edges': info['num_edges'],
                        'avg_degree': info['avg_degree'],
                        'loss': stats['loss'],
                        'policy_loss': stats['policy_loss'],
                        'value_loss': stats['value_loss'],
                    })

                rollout_obs.clear(); rollout_edge_feats.clear(); rollout_actions.clear(); rollout_rewards.clear(); rollout_dones.clear()

            if done:
                obs = env.reset(seed=int(rng.integers(0, 1_000_000)))
                episode += 1
                ep_t = 0
                ep_return = 0.0
            else:
                obs = next_obs

            step += 1
            pbar.update(1)

        pbar.close()

    print(f'Wrote metrics to: {metrics_path}')


if __name__ == '__main__':
    main()
