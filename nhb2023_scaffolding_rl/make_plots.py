from __future__ import annotations

"""画图工具：把 `run_experiments.py` 的输出画成曲线图/柱状图。

读取：
- trajectories.csv：每个条件的“每轮平均合作率”
- summary.csv：每个条件的起始/结束合作率

输出：
- coop_trajectories.png：合作率随时间变化
- coop_start_end.png：起始 vs 结束合作率
"""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


def main(run_dir: str = 'runs/hybrid_std085'):
    """对指定 run 目录生成图表。"""
    run = Path(run_dir)

    df = pd.read_csv(run / 'trajectories.csv')
    plt.figure(figsize=(10, 5))
    plt.plot(df['t'], df['static_mean'], label='Static')
    plt.plot(df['t'], df['random_mean'], label='Random (p=0.30)')
    plt.plot(df['t'], df['cluster_mean'], label='Coop clustering')
    plt.plot(df['t'], df['a2c_mean'], label='Learned planner (A2C)')
    plt.ylim(0, 1)
    plt.xlabel('t')
    plt.ylabel('mean cooperation')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    out = run / 'coop_trajectories.png'
    plt.savefig(out, dpi=160)
    print('saved', out)

    sumdf = pd.read_csv(run / 'summary.csv')
    plt.figure(figsize=(9, 4))
    labels = list(sumdf['condition'])
    x = range(len(labels))
    width = 0.35
    plt.bar([i - width/2 for i in x], sumdf['coop_start'], width=width, label='start')
    plt.bar([i + width/2 for i in x], sumdf['coop_end'], width=width, label='end')
    plt.xticks(list(x), labels, rotation=20, ha='right')
    plt.ylim(0, 1)
    plt.ylabel('cooperation')
    plt.legend()
    plt.tight_layout()
    out2 = run / 'coop_start_end.png'
    plt.savefig(out2, dpi=160)
    print('saved', out2)


if __name__ == '__main__':
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument('--run', type=str, default='runs/hybrid_std085')
    args = ap.parse_args()
    main(args.run)
