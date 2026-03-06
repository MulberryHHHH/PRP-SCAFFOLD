from __future__ import annotations

import argparse
import pandas as pd
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('csv', type=str)
    ap.add_argument('--out', type=str, default='plot.png')
    args = ap.parse_args()

    df = pd.read_csv(args.csv)

    # smooth coop_rate
    win = 200
    df['coop_smooth'] = df['coop_rate'].rolling(win, min_periods=1).mean()

    plt.figure(figsize=(10,4))
    plt.plot(df['step'], df['coop_smooth'], label='A2C planner (smoothed)')
    plt.xlabel('training step')
    plt.ylabel('cooperation rate')
    plt.ylim(0,1)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.out, dpi=160)
    print('saved', args.out)


if __name__ == '__main__':
    main()
