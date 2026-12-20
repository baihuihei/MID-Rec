"""
==================================================================
多粒度敏感性可视化: 1×4 一排柱状图
==================================================================
  Taobao-MM   Taobao-MM   MicroLens   MicroLens
    GAUC         AUC        GAUC         AUC
    [柱]        [柱]         [柱]         [柱]

每个面板都是柱状图 + 独立 y 轴:
  * 一行四个面板, 从左到右 x = 多粒度累积配置 1 → 7 递增;
  * 每个面板按自己的数据范围收紧 y 轴并标 4 位小数;
  * 最优柱用黑色粗边框圈出;
  * 具体 ε 组合见控制台打印的对照表。

用法:
    python plot_perf_dual_axis.py --out_dir /root/autodl-fs/log-总/analysis/output
    python plot_perf_dual_axis.py --out_dir ... --split   # 再拆成 4 个独立文件

输出:
    <out_dir>/fig_perf_row.pdf               1×4 一排图
    <out_dir>/fig1_Taobao-MM_GAUC.pdf ...    加 --split 时额外输出
==================================================================
"""
import os
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MultipleLocator

# ==================================================================
#  DATA 区 —— 请替换为真实数据 (当前为示例数值, 仅用于预览效果)
# ==================================================================

# ── 按数据集组织数据 ──────────────────────────────────────────
# 每个数据集: multi = 多粒度累积配置, 每条要有 auc / gauc
# 两个数据集的 n_res 与 eps_list 必须一一对应 (x 轴共用)
DATASETS = {
    "Taobao-MM": {
        "multi": [
            {"name": "abl_res_1", "eps_list": [0.1],                          "n_res": 1, "auc": 0.644368, "gauc": 0.614767},
            {"name": "abl_res_2", "eps_list": [0.1, 0.2],                     "n_res": 2, "auc": 0.644588, "gauc": 0.614908},
            {"name": "abl_res_3", "eps_list": [0.1, 0.2, 0.3],                "n_res": 3, "auc": 0.644313, "gauc": 0.614682},
            {"name": "abl_res_4", "eps_list": [0.1, 0.2, 0.3, 0.4],           "n_res": 4, "auc": 0.644435, "gauc": 0.614726},
            {"name": "abl_res_5", "eps_list": [0.1, 0.2, 0.3, 0.4, 0.6],      "n_res": 5, "auc": 0.644364, "gauc": 0.615171},
            {"name": "abl_res_6", "eps_list": [0.1, 0.2, 0.3, 0.5, 0.6],      "n_res": 6, "auc": 0.644752, "gauc": 0.615066},
            {"name": "abl_res_7", "eps_list": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6], "n_res": 7, "auc": 0.644515, "gauc": 0.614916},
        ],
    },
    "MicroLens_1M_MMCTR": {
        "multi": [
            {"name": "abl_res_1", "eps_list": [0.1],                          "n_res": 1, "auc": 0.802419, "gauc": 0.799118},
            {"name": "abl_res_2", "eps_list": [0.1, 0.2],                     "n_res": 2, "auc": 0.801470, "gauc": 0.787165},
            {"name": "abl_res_3", "eps_list": [0.1, 0.2, 0.3],                "n_res": 3, "auc": 0.834955, "gauc": 0.828348},
            {"name": "abl_res_4", "eps_list": [0.1, 0.2, 0.3, 0.4],           "n_res": 4, "auc": 0.821417, "gauc": 0.819449},
            {"name": "abl_res_5", "eps_list": [0.1, 0.2, 0.3, 0.4, 0.6],      "n_res": 5, "auc": 0.874198, "gauc": 0.866688},
            {"name": "abl_res_6", "eps_list": [0.1, 0.2, 0.3, 0.5, 0.6],      "n_res": 6, "auc": 0.838522, "gauc": 0.835343},
            {"name": "abl_res_7", "eps_list": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6], "n_res": 7, "auc": 0.846494, "gauc": 0.839623},
        ],
    },
}

DATASET_COLORS = {"Taobao-MM": "#d62728",            # 红 —— 与 Reds 热力图一致
                  "MicroLens_1M_MMCTR": "#1f77b4"}   # 蓝 —— 与 Blues 热力图一致

# 1×4 一排: 左边两个 Taobao-MM (GAUC, AUC), 右边两个 MicroLens (GAUC, AUC)
PANEL_ORDER = [
    ("gauc", "Taobao-MM"),      ("auc",  "Taobao-MM"),
    ("gauc", "MicroLens_1M_MMCTR"), ("auc",  "MicroLens_1M_MMCTR"),
]

BAR_WIDTH      = 0.62
GRID_FIGSIZE   = (16.0, 3.5)   # 1×4 一排图 (压低高度, 让每个面板宽大于高)
SINGLE_FIGSIZE = (6.4, 4.2)    # --split 时的单张子图

# ==================================================================
#  绘图
# ==================================================================
def _fmt_eps(eps_list):
    """把 eps 列表格式化为紧凑字符串，如 [0.1,0.2,0.3] -> '0.1 0.2 0.3'。"""
    return " ".join(f"{e:.1f}" for e in eps_list)


def _tick_step(span, target=4):
    """挑一个 4 位小数能表达、刻度数约等于 target 的步长 (不小于 1e-4)。"""
    base = 10.0 ** np.floor(np.log10(max(span, 1e-9) / max(target, 1)))
    for m in (1.0, 2.0, 2.5, 5.0, 10.0):
        if span / (base * m) <= target * 1.6:
            return max(base * m, 1e-4)
    return max(base * 10.0, 1e-4)


def _bar_panel(ax, cfgs, metric, ds):
    """单个面板: 一个数据集 + 一个指标的柱状图, 独立 y 轴, 最优柱加黑框。"""
    vals = np.array([c[metric] for c in cfgs], dtype=float)
    x = np.arange(len(vals))
    color = DATASET_COLORS[ds]

    ax.bar(x, vals, BAR_WIDTH, color=color, alpha=0.9,
           edgecolor="white", linewidth=0.8, zorder=3)

    # 最优柱: 同一位置重画一次, 盖一层加粗黑边
    i_best = int(np.argmax(vals))
    ax.bar([x[i_best]], [vals[i_best]], BAR_WIDTH, color=color,
           edgecolor="black", linewidth=2.0, zorder=4)

    # 独立 y 轴: 只包住本图数值, 4 位小数刻度
    lo, hi = float(vals.min()), float(vals.max())
    span = max(hi - lo, 1e-5)
    y_lo, y_hi = lo - span * 0.6, hi + span * 0.6
    ax.set_ylim(y_lo, y_hi)
    ax.yaxis.set_major_locator(MultipleLocator(_tick_step(y_hi - y_lo)))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.4f"))

    ax.set_xticks(x)
    ax.set_xticklabels([str(c["n_res"]) for c in cfgs], fontsize=8.5)
    ax.set_ylabel(metric.upper(), fontsize=10)
    ax.set_title(f"{ds}   {metric.upper()}", fontsize=11)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def _print_table(cfgs, metric, ds):
    """控制台打印 ε 组合对照表 (+ 每个配置的数值)。"""
    print(f"\n── [{ds}] {metric.upper()} ──")
    print(f"{'n_res':>6} {'eps_list':<40} {metric.upper():>10}")
    for c in cfgs:
        print(f"{c['n_res']:>6} {_fmt_eps(c['eps_list']):<40} {c[metric]:>10.6f}")


def plot_row(out_dir, fmt="pdf"):
    """1×4 一排图: 左两个 Taobao, 右两个 MicroLens; 不标 x 轴文字。"""
    fig, axes = plt.subplots(1, 4, figsize=GRID_FIGSIZE, sharex=True)
    for ax, (metric, ds) in zip(axes, PANEL_ORDER):
        _bar_panel(ax, DATASETS[ds]["multi"], metric, ds)

    # 每个面板自己有标题, 不再要整图标题; 上边只留面板标题的位置
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.97), w_pad=0.6)

    path = os.path.join(out_dir, f"fig_perf_row.{fmt}")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[Figure saved] {path}")


def plot_singles(out_dir, fmt="pdf"):
    """把 4 个面板拆成 4 个独立文件。"""
    for k, (metric, ds) in enumerate(PANEL_ORDER, start=1):
        fig, ax = plt.subplots(figsize=SINGLE_FIGSIZE)
        _bar_panel(ax, DATASETS[ds]["multi"], metric, ds)
        fig.tight_layout()

        path = os.path.join(out_dir, f"fig{k}_{ds}_{metric.upper()}.{fmt}")
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"[Figure saved] {path}")


def main():
    parser = argparse.ArgumentParser(
        description="1x4 row: GAUC/AUC x Taobao-MM/MicroLens (bar charts)")
    parser.add_argument("--out_dir", type=str, default="./analysis_output",
                        help="Output directory for the figures")
    parser.add_argument("--format", type=str, default="pdf", choices=["pdf", "png", "svg"],
                        help="Output figure format (default: pdf vector)")
    parser.add_argument("--split", action="store_true",
                        help="额外把 4 个面板拆成 4 个独立文件")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    print("=" * 60)
    print("Granularity Sensitivity -- 1x4 bar charts")
    print("=" * 60)

    # ε 组合对照表 (x 轴上的 1~7 对应这里的 n_res)
    for metric, ds in PANEL_ORDER:
        _print_table(DATASETS[ds]["multi"], metric, ds)

    plot_row(args.out_dir, args.format)
    if args.split:
        plot_singles(args.out_dir, args.format)

    print("\nDone.")


if __name__ == "__main__":
    main()
