from __future__ import annotations

"""基线（baseline）社会规划者。

这里的 *planner* 指一个函数：输入当前环境 env 和候选边列表 candidates，
对每条候选边输出一个建议动作：
- -1：建议删边（如果本来就有边）
-  0：建议不变
- +1：建议加边（如果本来没有边）

这些 baseline 对应 SI 里 "Social planners" 一节：
- Static network（静态网络）
- Random recommendations（随机推荐）
- Cooperative clustering（合作聚类，规则法）

注意：SI 里的 cooperative clustering baseline 还有更细的实现细节（focal players、替换规则、
每轮额外随机改动 5% 的潜在边等）。这里为了最小可运行，只做了一个简化代理：
"隔离最近背叛者 / 连接最近合作者"。
"""

import numpy as np


def planner_static(env, candidates):
    """静态网络 baseline：永远不推荐改边。"""
    return {edge: 0 for edge in candidates}


def planner_random(
    env,
    candidates,
    p_change: float = 0.30,
    rng: np.random.Generator | None = None,
):
    """随机推荐 baseline。

    对每条候选边独立处理：
    - 以 p_change 的概率：随机建议加边(+1) 或 删边(-1)
    - 否则：建议不变(0)

    注意：这里 planner 只是“建议”，最终是否改边由环境里的接受/拒绝机制决定。
    """
    if rng is None:
        rng = np.random.default_rng(0)

    acts: dict[tuple[int, int], int] = {}
    for (i, j) in candidates:
        if rng.random() < p_change:
            acts[(i, j)] = int(rng.choice([-1, 1]))
        else:
            acts[(i, j)] = 0
    return acts


def planner_coop_clustering(env, candidates, defect_threshold: float = 0.5):
    """规则版 cooperative clustering（简化代理）。

    直觉（非常粗糙但好理解）：
    - 如果一条“已有边”连接到最近一轮背叛者（prev_a0==0），建议删掉它 -> 倾向隔离背叛者
    - 如果一条“没有的边”连接两个最近一轮合作者（prev_a0==1），建议加上它 -> 倾向把合作者聚在一起

    参数：
      defect_threshold：预留接口，用于更复杂的“背叛概率”模型。
        目前我们只用 prev_a0 的 0/1。

    返回：
      dict[(i,j)] -> {-1,0,+1}
    """
    _ = defect_threshold  # kept to show where a probabilistic defector model would plug in.

    prev = env.prev_a0  # (n,) int8, last round's cooperate(1)/defect(0)

    acts: dict[tuple[int, int], int] = {}
    for (i, j) in candidates:
        edge_exists = env.G.has_edge(i, j)
        if edge_exists:
            # Break ties involving defectors.
            if (prev[i] == 0) or (prev[j] == 0):
                acts[(i, j)] = -1
            else:
                acts[(i, j)] = 0
        else:
            # Form ties between cooperators.
            if (prev[i] == 1) and (prev[j] == 1):
                acts[(i, j)] = 1
            else:
                acts[(i, j)] = 0

    return acts
