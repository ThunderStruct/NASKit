import os

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# Global plotting style (use seaborn-like if available, else fall back)
try:
    plt.style.use("seaborn-darkgrid")
except OSError:
    # Matplotlib may not ship seaborn styles; use a builtin as fallback.
    plt.style.use("ggplot")
plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
})


def load_results():
    """Load both comparison CSVs if present."""
    base_dir = os.path.dirname(__file__)
    weak_path = os.path.join(base_dir, "nasbench_sampling_comparison_weak_validity.csv")
    strong_path = os.path.join(base_dir, "nasbench_sampling_comparison.csv")

    df_weak = pd.read_csv(weak_path)
    df_strong = pd.read_csv(strong_path)

    return df_weak, df_strong


def plot_spec_validity(df_weak):
    """
    Plot NASBench-spec validity for NASLib vs NASKit.

    Uses the run where both samplers were evaluated with nasbench_is_valid_arch
    over 10,000 iterations.
    """
    df = df_weak.copy()
    df["spec_valid_fraction"] = df["total_valid"] / df["total_candidates"]

    plt.figure(figsize=(5.2, 4))
    colors = ["#4C72B0", "#55A868"]
    bars = plt.bar(df["sampler"], df["spec_valid_fraction"], color=colors)
    plt.ylabel("NASBench-spec valid fraction")
    plt.title("Spec-valid architectures (10,000 sampled per method)")
    plt.ylim(0, 1.0)
    for bar, v in zip(bars, df["spec_valid_fraction"]):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            v + 0.02,
            f"{v:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    plt.tight_layout()

    out_path = os.path.join(os.path.dirname(__file__), "nasbench_spec_validity.png")
    plt.savefig(out_path, dpi=200)
    return out_path


def plot_spec_valid_throughput(df_weak):
    """
    Plot throughput in terms of NASBench-spec valid architectures per second.

    Uses valid_samples_per_second from the spec-validity run.
    """
    df = df_weak.copy()

    plt.figure(figsize=(5.2, 4))
    colors = ["#4C72B0", "#55A868"]
    bars = plt.bar(df["sampler"], df["valid_samples_per_second"], color=colors)
    plt.ylabel("Spec-valid architectures per second")
    plt.title("Throughput (10,000 sampled per method)")
    for bar, v in zip(bars, df["valid_samples_per_second"]):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            v * 1.01 if v > 0 else 0.01,
            f"{v:.1f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    plt.tight_layout()

    out_path = os.path.join(os.path.dirname(__file__), "nasbench_spec_throughput.png")
    plt.savefig(out_path, dpi=200)
    return out_path


def plot_dataset_coverage(df_weak, df_strong):
    """
    Plot dataset coverage: fraction of sampled architectures that actually
    appear in NASBench-101.

    NASLib baseline: total_valid / total_candidates (strong CSV, query-based).
    NASKit Macro: nb101_present / total_candidates (strong CSV), i.e. how many
    of the Macro-generated architectures were found in NB101.
    """
    # Strong CSV: current semantics with nb101_present/nb101_missing
    df_s = df_strong.set_index("sampler")
    baseline = df_s.loc["naslib_baseline"]
    macro = df_s.loc["naskit_macro_sampler"]

    cov_baseline = baseline["total_valid"] / baseline["total_candidates"]
    cov_macro = macro["nb101_present"] / macro["total_candidates"]

    methods = ["naslib_baseline", "naskit_macro_sampler"]
    coverage = [cov_baseline, cov_macro]

    plt.figure(figsize=(5.2, 4))
    colors = ["#4C72B0", "#55A868"]
    bars = plt.bar(methods, coverage, color=colors)
    plt.ylabel("Fraction of sampled architectures\npresent in NASBench-101")
    plt.title("Dataset coverage (10,000 sampled per method)")
    plt.ylim(0, 1.0)
    for bar, v in zip(bars, coverage):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            v + 0.02,
            f"{v:.3%}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    plt.tight_layout()

    out_path = os.path.join(os.path.dirname(__file__), "nasbench_dataset_coverage.png")
    plt.savefig(out_path, dpi=200)
    return out_path


def plot_summary_pdf(df_strong, large_text: bool = False):
    """
    Create a single PDF figure with 3 side-by-side plots:
      1) Candidates/sec (all)
      2) Valid candidates/sec
      3) Invalid fraction

    Uses the summarized results from the main comparison CSV.
    """
    df = df_strong.set_index("sampler")
    baseline = df.loc["naslib_baseline"]
    macro = df.loc["naskit_macro_sampler"]

    labels = ["NASLib", "NASKit (Ours)"]

    cand_sec = [
        baseline["candidates_per_second"],
        macro["candidates_per_second"],
    ]
    valid_sec = [
        baseline["valid_samples_per_second"],
        macro["valid_samples_per_second"],
    ]
    if large_text:
        fig, axes = plt.subplots(1, 3, figsize=(10, 4.5))
        title_size = 14
        label_size = 12
        tick_size = 10
        annot_size = 10
    else:
        fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
        title_size = 10
        label_size = 9
        tick_size = 8
        annot_size = 8

    # Candidates/sec
    ax = axes[0]
    bars = ax.bar(labels, cand_sec, color=["#4C72B0", "#55A868"])
    ax.set_title("Candidates per second (all)", fontsize=title_size)
    ax.set_ylabel("Candidates/sec", fontsize=label_size)
    ax.tick_params(labelsize=tick_size)
    for bar, v in zip(bars, cand_sec):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v * 1.01,
            f"{v:.1f}",
            ha="center",
            va="bottom",
            fontsize=annot_size,
        )

    # Valid candidates/sec
    ax = axes[1]
    bars = ax.bar(labels, valid_sec, color=["#4C72B0", "#55A868"])
    ax.set_title("Valid candidates per second", fontsize=title_size)
    ax.set_ylabel("Valid candidates/sec", fontsize=label_size)
    ax.tick_params(labelsize=tick_size)
    for bar, v in zip(bars, valid_sec):
        y = v * 1.01 if v > 0 else 0.01
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            y,
            f"{v:.3f}",
            ha="center",
            va="bottom",
            fontsize=annot_size,
        )

    # Expected cumulative valid line plot (replaces invalid-fraction bar)
    ax = axes[2]
    n_samples = int(baseline["total_candidates"])
    p_baseline = baseline["total_valid"] / baseline["total_candidates"]
    p_macro = macro["total_valid"] / macro["total_candidates"]

    x = np.linspace(0, n_samples, 200)
    y_baseline = p_baseline * x
    y_macro = p_macro * x

    ax.plot(x, y_baseline, label="NASLib", color="#4C72B0", linewidth=2)
    ax.plot(x, y_macro, label="NASKit (Ours)", color="#55A868", linewidth=2)
    title_text = "Expected cumulative valid candidates" if not large_text else "Expected cumulative valids"
    ax.set_title(title_text, fontsize=title_size)
    ax.set_xlabel("Sampled architectures", fontsize=label_size)
    ax.set_ylabel("Expected cumulative valids", fontsize=label_size)
    ax.tick_params(labelsize=tick_size)
    ax.legend(fontsize=annot_size)

    fig.suptitle(
        "NASLib vs NASKit NASBench-101 Sampling Comparison\n"
        "(10,000 iterations per method)",
        fontsize=title_size + 2 if large_text else title_size,
    )
    fig.tight_layout(rect=[0, 0.0, 1, 0.9])

    suffix = "_large" if large_text else ""
    out_path = os.path.join(
        os.path.dirname(__file__),
        f"nasbench_sampling_summary{suffix}.pdf",
    )
    fig.savefig(out_path)
    return out_path


def plot_cumulative_valid_lines(df_strong):
    """
    Line plot: cumulative expected valid architectures vs. sampled count.

    Uses total_valid / total_candidates as an empirical per-sample validity
    probability, then draws linear trajectories over 10,000 iterations.
    """
    df = df_strong.set_index("sampler")
    baseline = df.loc["naslib_baseline"]
    macro = df.loc["naskit_macro_sampler"]

    n_samples = int(baseline["total_candidates"])

    p_baseline = baseline["total_valid"] / baseline["total_candidates"]
    p_macro = macro["total_valid"] / macro["total_candidates"]

    x = np.linspace(0, n_samples, 200)
    y_baseline = p_baseline * x
    y_macro = p_macro * x

    plt.figure(figsize=(6, 4))
    plt.plot(x, y_baseline, label="NASLib (expected)", color="#4C72B0", linewidth=2)
    plt.plot(x, y_macro, label="NASKit (expected)", color="#55A868", linewidth=2)
    plt.xlabel("Number of sampled architectures")
    plt.ylabel("Expected cumulative valid architectures")
    plt.title("Expected cumulative valid count vs iterations\n(10,000-sample experiment)")
    plt.legend()
    plt.tight_layout()

    out_path = os.path.join(os.path.dirname(__file__), "nasbench_cumulative_valid_expected.png")
    plt.savefig(out_path, dpi=200)
    return out_path


def main():
    df_weak, df_strong = load_results()

    spec_path = plot_spec_validity(df_weak)
    thr_path = plot_spec_valid_throughput(df_weak)
    cov_path = plot_dataset_coverage(df_weak, df_strong)
    summary_path = plot_summary_pdf(df_strong, large_text=False)
    summary_large_path = plot_summary_pdf(df_strong, large_text=True)
    cum_valid_path = plot_cumulative_valid_lines(df_strong)

    print("Saved plots:")
    print(" -", spec_path)
    print(" -", thr_path)
    print(" -", cov_path)
    print(" -", summary_path)
    print(" -", summary_large_path)
    print(" -", cum_valid_path)


if __name__ == "__main__":
    main()
