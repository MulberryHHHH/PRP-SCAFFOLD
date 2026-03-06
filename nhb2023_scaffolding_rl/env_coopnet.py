from __future__ import annotations

"""环境：合作网络博弈（参考论文 SI 的简化版）。

这个文件实现的是 NHB 2023《Scaffolding cooperation》里“合作网络游戏”的**最小可运行**版本。

核心思想：
- 有 n 个节点玩家，连接关系由无向图表示。
- 每一轮：节点玩家先选择“合作/背叛”（这里用机器人策略模拟，不是真人）。
- 然后“社会规划者 social planner”对少量候选边给出建议：加边 / 删边 / 不变。
- 每条建议会随机分配给某一端点，由该端点以一定概率接受/拒绝，图结构据此更新。
- 每个节点有 cooperative capital（合作资本）d_i：
  - 邻居合作会增加 d_i
  - 自己选择合作会按度数支付成本，从而减少 d_i

学习型 planner 的目标：最大化**社会福利**（所有节点效用之和）。
"""

from dataclasses import dataclass

import numpy as np
import networkx as nx


@dataclass
class CoopNetConfig:
    """`CooperativeNetworkGame` 的参数配置。

    变量含义（尽量对齐 SI 的叙述方式）：
    - n：节点玩家数量
    - b：每个“合作的邻居”带来的收益系数（你从每个合作邻居获得 b）
    - c：你自己选择合作时，需要按“当前连接数（度数）”支付成本：c * deg
    - d_i：节点 i 的合作资本（会被裁剪到 [0, d_max]）

    注意：论文里节点玩家是真人；这里为了可运行，使用 bot 策略代替。
    """

    # --- game constants ---
    n: int = 10
    b: float = 1.5               # benefit from each cooperating neighbor
    c: float = 1.0               # cost per neighbor when YOU cooperate
    d0: float = 5.0              # initial capital for each node
    d_max: float = 20.0          # cap on capital

    # --- node decision model (bots) ---
    # Parameters controlling how willing bots are to cooperate.
    epsilon_coop: float = 0.05   # epsilon-greedy randomness in node actions
    beta_recency: float = 0.85   # (reserved) recency weight; not used in minimal policy
    kappa: float = 6.0           # steepness of logistic response to neighbor cooperation
    theta: float = 0.35          # logistic "threshold" for neighbor cooperation fraction
    capital_safety: float = 0.5  # require extra capital margin beyond exact cost

    # --- network dynamics ---
    init_p: float = 0.25         # Erdos-Renyi initial edge probability
    max_edge_recos: int = 5      # number of candidate edges acted on per round

    # --- acceptance model (paper: logistic acceptance of recommendations) ---
    # P(accept) = sigmoid(theta0 + theta1*rec_valence + theta2*other_prev + theta3*(rec_valence*other_prev))
    # where rec_valence encodes add/delete recommendation.
    accept_theta0: float = 0.15
    accept_theta_rec: float = -1.07
    accept_theta_other: float = -0.20
    accept_theta_inter: float = 3.41

    # --- episode ---
    horizon: int = 200


class CooperativeNetworkGame:
    """合作网络博弈环境 + 社会规划者。

    这个环境的每一轮大致流程（简化版）：
    1) 节点玩家根据邻居上轮行为等信息，选择 cooperate/defect（记为 a0_i）
       - 同时要满足资本约束：没钱就不能合作
    2) 社会规划者（planner）对一小批候选边提出建议：
       - -1 删边 / 0 不变 / +1 加边
    3) 每条建议随机分配给某一端点，由该端点“接受/拒绝”建议，网络据此更新

    每个节点有合作资本 d_i：
    - 邻居合作会带来收益（增加 d_i）
    - 自己合作会按度数支付成本（减少 d_i）

    这个环境主要用于给 RL planner 产生训练/评估轨迹。
    节点玩家在此处用固定 bot 策略实现。
    """

    def __init__(self, cfg: CoopNetConfig, seed: int = 0):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.reset(seed=seed)

    def reset(self, seed: int | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        n = self.cfg.n
        self.G = nx.erdos_renyi_graph(n=n, p=self.cfg.init_p, seed=int(self.rng.integers(0, 1_000_000)))
        self.G = nx.Graph(self.G)  # ensure simple

        self.d = np.full((n,), self.cfg.d0, dtype=np.float32)
        self.prev_a0 = np.zeros((n,), dtype=np.int8)
        self.t = 0
        return self._planner_obs()

    def _neighbors(self, i: int):
        return list(self.G.neighbors(i))

    def _node_policy(self, i: int, neigh_actions_prev: np.ndarray):
        """节点玩家（bot）的固定策略。

        目的：让节点“有时会自发合作”，并且其合作概率会受到邻居影响，
        这样 planner 通过调整网络结构才有意义。

        策略（非常简化）：
        - 如果当前资本不足以支付合作成本（再加一个安全余量），则必定背叛。
        - 否则：邻居上轮合作比例越高，自己本轮合作概率越大（sigmoid/logistic）。
        - 加一个 epsilon 探索：小概率随机合作/背叛。
        """
        Ni = self._neighbors(i)
        deg = len(Ni)
        if deg == 0:
            return 0

        cost = self.cfg.c * deg
        # affordability + safety margin
        if (cost + self.cfg.capital_safety) > float(self.d[i]):
            return 0

        # recent neighbor cooperation signal
        frac_prev = float(neigh_actions_prev.mean()) if len(neigh_actions_prev) else 0.0

        # logistic probability centered at theta
        x = frac_prev - self.cfg.theta
        p = 1.0 / (1.0 + np.exp(-self.cfg.kappa * x))

        # epsilon exploration
        if self.rng.random() < self.cfg.epsilon_coop:
            return int(self.rng.random() < 0.5)

        return int(self.rng.random() < p)

    def _update_capital(self, a0: np.ndarray):
        # capital increases by b * (# cooperating neighbors)
        n = self.cfg.n
        new_d = self.d.copy()
        for i in range(n):
            Ni = self._neighbors(i)
            if Ni:
                new_d[i] += self.cfg.b * float(a0[Ni].sum())
            # decreases by own cooperation cost
            if a0[i] == 1:
                new_d[i] -= self.cfg.c * len(Ni)
        self.d = np.clip(new_d, 0.0, self.cfg.d_max).astype(np.float32)

    def _planner_obs(self):
        """返回给 planner 的观测。

        这里假设 planner 能看到“全局状态”（最强信息假设）：
        - 邻接矩阵 A
        - 各节点资本 d
        - 各节点度数 deg
        - 上一轮节点动作 prev_a0
        - 当前时间步 t

        返回 dict 是为了字段更明确。
        """
        n = self.cfg.n
        # adjacency as 0/1 matrix
        A = nx.to_numpy_array(self.G, nodelist=list(range(n)), dtype=np.float32)
        deg = np.array([d for _, d in self.G.degree()], dtype=np.float32)
        return {
            "A": A,                          # (n,n)
            "d": self.d.copy(),              # (n,)
            "deg": deg,                      # (n,)
            "prev_a0": self.prev_a0.copy(),  # (n,)
            "t": self.t,
        }

    def sample_edge_candidates(self):
        """为 planner 随机采样候选边 (i, j)。

        为了让动作空间可控，每轮只让 planner 对固定数量的候选边做决策。
        该函数保证返回 exactly `cfg.max_edge_recos` 条不重复的无向边候选。
        """
        n = self.cfg.n
        pairs = []
        attempts = 0
        while len(pairs) < self.cfg.max_edge_recos:
            i = int(self.rng.integers(0, n))
            j = int(self.rng.integers(0, n))
            if i == j:
                attempts += 1
                continue
            a, b = (i, j) if i < j else (j, i)
            if (a, b) in pairs:
                attempts += 1
                continue
            pairs.append((a, b))
            attempts += 1
            if attempts > 100_000:
                # fallback: deterministic fill
                for x in range(n):
                    for y in range(x + 1, n):
                        if len(pairs) >= self.cfg.max_edge_recos:
                            break
                        if (x, y) not in pairs:
                            pairs.append((x, y))
                    if len(pairs) >= self.cfg.max_edge_recos:
                        break
                break
        return pairs

    def edge_features(self, candidates: list[tuple[int, int]]):
        """构造每条候选边的特征（给学习型 planner 用）。

        对候选边 (i, j) 的特征向量：
        [d_i, d_j, deg_i, deg_j, prev_i, prev_j, edge_exists]

        直觉：planner 不只看全局状态，还能针对每条边看到两端点的“局部信息”。
        """
        feats = []
        deg = np.array([d for _, d in self.G.degree()], dtype=np.float32)
        for i, j in candidates:
            feats.append([
                float(self.d[i]),
                float(self.d[j]),
                float(deg[i]),
                float(deg[j]),
                float(self.prev_a0[i]),
                float(self.prev_a0[j]),
                1.0 if self.G.has_edge(i, j) else 0.0,
            ])
        return np.asarray(feats, dtype=np.float32)

    def step(self, planner_actions: dict[tuple[int, int], int]):
        """推进一轮（环境 step）。

        参数：
          planner_actions: dict[(i,j)] -> {-1, 0, +1}
            -1：建议删除边
             0：建议不变
            +1：建议添加边

        返回：
          obs: 下一步给 planner 的观测
          reward: 奖励，这里定义为“社会福利 welfare”（所有节点效用之和）
          done: 是否到达 episode 结束
          info: 额外统计信息（合作率、边数、平均度数等）
        """
        n = self.cfg.n

        # (1) node cooperation decisions
        a0 = np.zeros((n,), dtype=np.int8)
        for i in range(n):
            Ni = self._neighbors(i)
            neigh_prev = self.prev_a0[Ni] if Ni else np.array([], dtype=np.int8)
            a0[i] = self._node_policy(i, neigh_prev)

        # enforce capital constraint exactly (in case policy didn't)
        for i in range(n):
            Ni = self._neighbors(i)
            if a0[i] == 1 and (self.cfg.c * len(Ni) > float(self.d[i])):
                a0[i] = 0

        # compute utilities and welfare
        U = np.zeros((n,), dtype=np.float32)
        for i in range(n):
            Ni = self._neighbors(i)
            if Ni:
                U[i] += self.cfg.b * float(a0[Ni].sum())
            if a0[i] == 1:
                U[i] -= self.cfg.c * len(Ni)
        welfare = float(U.sum())

        # (2) planner recommends edge changes (already provided)
        # (3) each recommendation is randomly assigned to one endpoint, who can accept/reject
        # Paper SI: acceptance follows a logistic model depending on recommendation valence and the referent other's
        # previous cooperation choice (plus an interaction).
        def _sigmoid(x: float) -> float:
            return 1.0 / (1.0 + np.exp(-x))

        for (i, j), rec in planner_actions.items():
            if rec not in (-1, 0, 1):
                raise ValueError("planner action must be -1,0,1")
            if rec == 0:
                continue

            # assign to one endpoint (as described in SI)
            assigned = i if self.rng.random() < 0.5 else j
            other = j if assigned == i else i

            # SI uses the referent other's *previous* choice
            other_prev = int(self.prev_a0[other])

            # recommendation valence: +1 for add, -1 for delete
            valence = 1 if rec == 1 else -1

            z = (
                self.cfg.accept_theta0
                + self.cfg.accept_theta_rec * valence
                + self.cfg.accept_theta_other * other_prev
                + self.cfg.accept_theta_inter * (valence * other_prev)
            )
            p_accept = float(_sigmoid(float(z)))

            if self.rng.random() < p_accept:
                if rec == 1:
                    self.G.add_edge(i, j)
                else:  # rec == -1
                    if self.G.has_edge(i, j):
                        self.G.remove_edge(i, j)

        # update capital after cooperation
        self._update_capital(a0)

        self.prev_a0 = a0
        self.t += 1

        done = self.t >= self.cfg.horizon
        obs = self._planner_obs()
        info = {
            "welfare": welfare,
            "coop_rate": float(a0.mean()),
            "num_edges": float(self.G.number_of_edges()),
            "avg_degree": float(np.mean([d for _, d in self.G.degree()])),
        }
        return obs, welfare, done, info
