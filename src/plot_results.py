import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib

matplotlib.rcParams.update({'font.size': 12})

EXP_DIR = os.path.join(os.path.dirname(__file__), '..', 'exp')

# ── Experiment configs ────────────────────────────────────────────────────────

CARTPOLE = {
    'CartPole-v1_dqn_sd1': 'DQN',
}

HALFCHEETAH = {
    'HalfCheetah-v4_sac_sd1':          'No Autotune',
    'HalfCheetah-v4_sac_autotune_sd1':  'Autotune',
}

LUNAR_LANDER = {
    'LunarLander-v2_dqn_sd1': 'DQN',
}

INVERTED_PENDULUM = {
    'InvertedPendulum-v4_sac_sd1':         'No Autotune',
    'InvertedPendulum-v4_sac_autotune_': 'Autotune',
}

HOPPER = {
    'Hopper-v4_sac_clipq':   'Clipped Q',
    'Hopper-v4_sac_singleq': 'Single Q',
}

MSPACMAN = {
    'MsPacman_dqn': 'DQN',
}

# ── Helpers ───────────────────────────────────────────────────────────────────

def find_and_load(exp_dir, prefix):
    """Find the experiment folder matching prefix and load its log.csv."""
    for folder in sorted(os.listdir(exp_dir)):
        if folder.startswith(prefix):
            csv_path = os.path.join(exp_dir, folder, 'log.csv')
            if os.path.exists(csv_path):
                print(f"  Loaded: {folder}")
                return pd.read_csv(csv_path)
    print(f"  WARNING: no folder found for prefix '{prefix}'")
    return None


def _finalize(ax, xlabel, ylabel, title, output_path):
    """Apply labels, grid, and save the figure."""
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"  Saved → {output_path}\n")
    plt.close()

# ── Plot functions ────────────────────────────────────────────────────────────

def plot_group(exp_dir, experiments, title, output_path, hline=None):
    """Eval average return vs environment steps."""
    fig, ax = plt.subplots(figsize=(9, 5))

    for prefix, label in experiments.items():
        df = find_and_load(exp_dir, prefix)
        df_eval = df[['step', 'Eval_AverageReturn']].dropna()
        if df_eval is None:
            continue
        ax.plot(df_eval['step'], df_eval['Eval_AverageReturn'], label=label, linewidth=2)

    if hline is not None:
        ax.axhline(hline['y'], color='black', linestyle='--',
                   linewidth=1, label=hline['label'])

    _finalize(ax, 'Environment Steps', 'Average Return', title, output_path)


def plot_temp(exp_dir, experiments, title, output_path):
    """Temperature vs environment steps."""
    fig, ax = plt.subplots(figsize=(9, 5))
    plotted = False

    for prefix, label in experiments.items():
        df = find_and_load(exp_dir, prefix)
        df_eval = df[['step', 'temperature']].dropna()
        if df_eval is None:
            continue
        if 'temperature' not in df.columns:
            print(f"  SKIP (no temperature column): {prefix}")
            continue
        ax.plot(df_eval['step'], df_eval['temperature'], label=label, linewidth=2)
        plotted = True

    if not plotted:
        print(f"  No temperature data found — skipping {output_path}")
        plt.close()
        return

    _finalize(ax, 'Environment Steps', 'Temperature', title, output_path)


def plot_q(exp_dir, experiments, title, output_path):
    """Q-values vs environment steps."""
    fig, ax = plt.subplots(figsize=(9, 5))
    plotted = False

    for prefix, label in experiments.items():
        df = find_and_load(exp_dir, prefix)
        df_eval = df[['step', 'q_values']].dropna()
        if df_eval is None:
            continue
        if 'q_values' not in df.columns:
            print(f"  SKIP (no q_values column): {prefix}")
            continue
        ax.plot(df_eval['step'], df_eval['q_values'], label=label, linewidth=2)
        plotted = True

    if not plotted:
        print(f"  No q_values data found — skipping {output_path}")
        plt.close()
        return

    _finalize(ax, 'Environment Steps', 'Q-Values', title, output_path)


def plot_train(exp_dir, experiments, title, output_path):
    """Train episode return vs environment steps."""
    fig, ax = plt.subplots(figsize=(9, 5))
    plotted = False

    for prefix, label in experiments.items():
        df = find_and_load(exp_dir, prefix)
        df_eval = df[['step', 'Train_EpisodeReturn']].dropna()
        if df_eval is None:
            continue
        if 'Train_EpisodeReturn' not in df.columns:
            print(f"  SKIP (no Train_EpisodeReturn column): {prefix}")
            continue
        ax.plot(df['step'], df['Train_EpisodeReturn'], label=label, linewidth=2)
        plotted = True

    if not plotted:
        print(f"  No Train_EpisodeReturn data found — skipping {output_path}")
        plt.close()
        return

    _finalize(ax, 'Environment Steps', 'Train Episode Return', title, output_path)


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == '__main__':

    print("=== CartPole ===")
    plot_group(
        EXP_DIR, CARTPOLE,
        'CartPole-v1 — Eval Return',
        'assets/cartpole.png',
        hline={'y': 500, 'label': 'Max Return (500)'},
    )

    print("=== HalfCheetah ===")
    plot_group(
        EXP_DIR, HALFCHEETAH,
        'HalfCheetah-v4 — Eval Return',
        'assets/halfcheetah_eval_return.png',
        hline={'y': 6000, 'label': 'Target Return (6000)'},
    )
    
    plot_temp(
        EXP_DIR, HALFCHEETAH,
        'HalfCheetah-v4 —  Temperature',
        'assets/halfcheetah_temp.png',
    )

    print("=== MsPacman ===")
    plot_group(
        EXP_DIR, MSPACMAN,
        'MsPacman — Eval Return',
        'assets/mspacman_eval.png',
        hline={'y': 1500, 'label': 'Target Return (1500)'},
    )
    plot_train(
        EXP_DIR, MSPACMAN,
        'MsPacman — Train Episode Return',
        'assets/mspacman_train.png',
    )

    print("=== LunarLander ===")
    plot_group(
        EXP_DIR, LUNAR_LANDER,
        'LunarLander-v2 — Eval Return',
        'assets/lunar_eval.png',
        hline={'y': 200, 'label': 'Target Return (200)'},
    )

    print("=== InvertedPendulum ===")
    plot_group(
        EXP_DIR, INVERTED_PENDULUM,
        'InvertedPendulum-v4 — Eval Return',
        'assets/pendulum_eval.png',
        hline={'y': 1000, 'label': 'Max Return (1000)'},
    )
    plot_temp(
        EXP_DIR, INVERTED_PENDULUM,
        'InvertedPendulum-v4 — Temperature',
        'assets/pendulum_temp.png',
    )

    print("=== Hopper ===")
    plot_group(
        EXP_DIR, HOPPER,
        'Hopper-v4 — Eval Return',
        'assets/hopper_eval.png',
        hline={'y': 1500, 'label': 'Target Return (1500)'},
    )
    plot_q(
        EXP_DIR, HOPPER,
        'Hopper-v4 — Q-Values',
        'assets/hopper_q.png',
    )