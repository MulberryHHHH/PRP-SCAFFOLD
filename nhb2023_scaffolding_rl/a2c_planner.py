from __future__ import annotations

"""A2C 学习型 planner（社会规划者）。

这个文件实现了一个最小的 Advantage Actor-Critic (A2C) 智能体，用来扮演论文里的
“社会规划者 social planner”。

重要区别：planner **不控制节点玩家的合作/背叛动作**，它只负责对少量候选边给出建议：
- 删边(-1)
- 不变(0)
- 加边(+1)

每个时间步 t：
- planner 观察到“全局状态”（flatten 后的向量） + “每条候选边的局部特征”
- 输出每条候选边的 3 分类分布（Categorical），采样得到动作

训练目标：最大化折扣回报（reward 定义为社会福利 = 所有节点效用之和）。
这相当于用 A2C MLP 来近似论文里的 GraphNet planner。
"""

from dataclasses import dataclass

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
except Exception:  # pragma: no cover
    # Allows importing this file even if torch isn't installed, as long as you
    # don't construct the planner.
    torch = None
    nn = None
    optim = None


@dataclass
class A2CConfig:
    """A2C 的超参数配置。"""

    lr: float = 3e-4
    gamma: float = 0.99
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 1.0

    rollout_len: int = 64
    batch_size: int = 64  # (kept) in this minimal impl we update on each rollout


class PlannerNet(nn.Module):
    """策略网络 + 价值网络（带按边条件化）。

    输入：
      - x_state: (B, obs_dim) 展平后的全局状态向量
      - x_edge:  (B, K, edge_dim) 每条候选边的特征（K 是候选边数量）

    输出：
      - logits: (B, K, 3)  每条边对应 3 个动作（删/不变/加）的 logits
      - value:  (B,)      状态价值 V(s)

    这是对论文 GraphNet planner 的一个“轻量替代/近似”。
    """

    def __init__(self, obs_dim: int, edge_dim: int, hidden: int = 256):
        super().__init__()
        self.state_enc = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        self.edge_enc = nn.Sequential(
            nn.Linear(edge_dim, hidden),
            nn.Tanh(),
        )
        self.pi_head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 3),
        )
        self.v_head = nn.Linear(hidden, 1)

    def forward(self, x_state: torch.Tensor, x_edge: torch.Tensor):
        hs = self.state_enc(x_state)                  # (B,H)
        he = self.edge_enc(x_edge)                    # (B,K,H)
        h = he + hs.unsqueeze(1)                      # (B,K,H)
        logits = self.pi_head(h)                      # (B,K,3)
        value = self.v_head(hs).squeeze(-1)           # (B,)
        return logits, value


class A2CPlanner:
    def __init__(self, obs_dim: int, edge_dim: int, cfg: A2CConfig):
        if torch is None:
            raise RuntimeError(
                "PyTorch is not available. Install torch (CPU) first: python -m pip install --user torch"
            )
        self.cfg = cfg
        self.edge_dim = edge_dim
        self.net = PlannerNet(obs_dim=obs_dim, edge_dim=edge_dim)
        self.opt = optim.Adam(self.net.parameters(), lr=cfg.lr)

    @staticmethod
    def flatten_obs(obs: dict) -> np.ndarray:
        A = obs["A"].astype(np.float32).reshape(-1)
        d = obs["d"].astype(np.float32).reshape(-1)
        deg = obs.get("deg", np.zeros_like(obs["d"], dtype=np.float32)).astype(np.float32).reshape(-1)
        prev = obs["prev_a0"].astype(np.float32).reshape(-1)
        t = np.array([obs["t"]], dtype=np.float32)
        return np.concatenate([A, d, deg, prev, t], axis=0)

    def act(self, obs_vec: np.ndarray, edge_feats: np.ndarray):
        """根据当前观测，为每条候选边采样一个动作。

        参数：
          edge_feats: (K, edge_dim)

        返回：
          actions_idx: (K,) 取值 {0,1,2}，稍后会映射为 {-1,0,+1}
          value: 当前状态的价值估计 V(s)
        """
        x_state = torch.from_numpy(obs_vec).float().unsqueeze(0)          # (1,obs)
        x_edge = torch.from_numpy(edge_feats).float().unsqueeze(0)        # (1,K,edge)
        logits, value = self.net(x_state, x_edge)                         # (1,K,3), (1,)
        dist = torch.distributions.Categorical(logits=logits)
        a = dist.sample().squeeze(0)                                      # (K,)
        return a.detach().cpu().numpy(), float(value.detach().cpu())

    def update(self, obs_vecs, edge_featss, actions_idx, rewards, dones):
        """用一个 rollout（轨迹片段）做一次 A2C 更新。

        做法：
        - 先用 rewards 计算每个时刻的 return（这里不做额外 bootstrap）
        - 重新前向计算 logits 和 values（保证梯度能回传）
        - policy loss：-logπ(a|s) * advantage
        - value loss：MSE(returns, values)
        - entropy：鼓励探索
        """
        gamma = self.cfg.gamma

        # compute returns (no bootstrapping beyond rollout)
        R = 0.0
        returns = []
        for r, done in zip(reversed(rewards), reversed(dones)):
            if done:
                R = 0.0
            R = float(r) + gamma * R
            returns.append(R)
        returns = list(reversed(returns))

        obs_t = torch.from_numpy(np.stack(obs_vecs)).float()              # (T,obs)
        edge_t = torch.from_numpy(np.stack(edge_featss)).float()          # (T,K,edge)
        act_t = torch.from_numpy(np.stack(actions_idx)).long()            # (T,K)
        returns_t = torch.tensor(returns, dtype=torch.float32)            # (T,)

        logits, values = self.net(obs_t, edge_t)                           # logits (T,K,3), values (T,)

        logp_all = torch.log_softmax(logits, dim=-1)                       # (T,K,3)
        logp = logp_all.gather(-1, act_t.unsqueeze(-1)).squeeze(-1)        # (T,K)
        logp_mean = logp.mean(dim=1)                                       # (T,)

        p = torch.softmax(logits, dim=-1)
        entropy = (-(p * logp_all).sum(dim=-1)).mean()                    # scalar

        adv = (returns_t - values).detach()
        policy_loss = -(logp_mean * adv).mean()
        value_loss = 0.5 * ((returns_t - values) ** 2).mean()

        loss = policy_loss + self.cfg.value_coef * value_loss - self.cfg.entropy_coef * entropy

        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.cfg.max_grad_norm)
        self.opt.step()

        return {
            "loss": float(loss.detach().cpu()),
            "policy_loss": float(policy_loss.detach().cpu()),
            "value_loss": float(value_loss.detach().cpu()),
            "entropy": float(entropy.detach().cpu()),
        }
