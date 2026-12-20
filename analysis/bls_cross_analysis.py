"""
==================================================================
BLS 层数 × 组数 热力图分析 (GAUC)
==================================================================
数据已固化在下方 DATASETS 中, 无需外部 JSON:
    图 1: Taobao-MM          红色热力图 (cmap = Reds)
    图 2: MicroLens_1M_MMCTR 蓝色热力图 (cmap = Blues)

每张图: 行 = 分组组数 (4 行), 列 = BLS 层数 (5 列), 色深 = GAUC,
        最大值格用加粗黑框圈出; 同时在控制台打边际分析。

用法:
    python bls_cross_analysis.py --out_dir /root/autodl-fs/log-总/analysis/output
    (可加 --format png 导位图, 默认 pdf 矢量图)

输出:
    <out_dir>/fig1_bls_heatmap_Taobao-MM.pdf
    <out_dir>/fig2_bls_heatmap_MicroLens_1M_MMCTR.pdf
==================================================================
"""
import os, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ==================================================================
#  DATA 区 —— 行 = 层数 (layers), 列 = 组数 (groups), 值 = GAUC
# ==================================================================
DATASETS = {
    "Taobao-MM": {
        "cmap": "Reds",          # 红色热力图
        "layers": [1, 2, 3, 4, 5],
        "groups": ["G=2", "G=3", "G=4", "G=5"],
        "gauc": [
            [0.615068, 0.615148, 0.614661, 0.615221],
            [0.615189, 0.615546, 0.615101, 0.615088],
            [0.615130, 0.615269, 0.615437, 0.615142],
            [0.615156, 0.615292, 0.615013, 0.615099],
            [0.615037, 0.615124, 0.615031, 0.615046],
        ],
    },
    "MicroLens_1M_MMCTR": {
        "cmap": "Blues",         # 蓝色热力图
        "layers": [1, 2, 3, 4, 5],
        "groups": ["G=2", "G=3", "G=4", "G=5"],
        "gauc": [
            [0.690834, 0.798961, 0.829053, 0.707485],
            [0.774350, 0.847140, 0.738699, 0.729721],
            [0.805695, 0.866688, 0.795360, 0.697541],
            [0.859589, 0.805695, 0.799509, 0.686684],
            [0.845626, 0.797526, 0.762032, 0.631251],
        ],
    },
}


def plot_single_heatmap(ax, mat, row_labels, col_labels, xlabel, ylabel, title,
                        cmap, fmt=".5f"):
    """在给定 ax 上画一个美观的热力图。
    风格: 细白网格线 + 最大值加粗黑框 + 黑底白字。
    mat 形状为 (len(row_labels), len(col_labels))。"""
    mat = np.array(mat)
    n_rows, n_cols = mat.shape
    im = ax.imshow(mat, cmap=cmap, aspect="auto")

    # ── 细白网格线 (参考样式) ──
    ax.set_xticks(np.arange(n_cols))
    ax.set_yticks(np.arange(n_rows))
    ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=0.8)
    ax.tick_params(which="minor", size=0)

    ax.set_xticklabels(col_labels, fontsize=10)
    ax.set_yticklabels(row_labels, fontsize=10)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12)

    # ── 最大值: 加粗黑框 (不填充) + 白字 (最大值格本身色深) ──
    best = np.unravel_index(np.argmax(mat), mat.shape)
    bi, bj = best
    ax.add_patch(plt.Rectangle((bj - 0.5, bi - 0.5), 1, 1,
                               fill=False, edgecolor="black",
                               lw=3.0, zorder=3))
    for i in range(n_rows):
        for j in range(n_cols):
            if (i, j) == (bi, bj):
                ax.text(j, i, f"{mat[i, j]:{fmt}}", ha="center", va="center",
                        fontsize=9, color="white", fontweight="bold", zorder=4)
            else:
                ax.text(j, i, f"{mat[i, j]:{fmt}}", ha="center", va="center",
                        fontsize=8)
    return im, best


def plot_dataset(out_dir, ds_name, entry, fmt="pdf", fig_no=1):
    """为一个数据集画 组数(4 行) × 层数(5 列) 的 GAUC 热力图, 并打边际分析。"""
    layers = entry["layers"]
    groups = entry["groups"]
    cmap = entry["cmap"]
    # 原始数据是 [层数][组数], 转置后变为 4 行(组数) × 5 列(层数)
    mat = np.array(entry["gauc"], dtype=float).T

    fig, ax = plt.subplots(figsize=(9, 5.5))
    im, _ = plot_single_heatmap(
        ax, mat, groups, [f"L={l}" for l in layers],
        xlabel="BLS Layers", ylabel="Number of Groups",
        title=f"GAUC by Groups $\\times$ BLS Layers ({ds_name})",
        cmap=cmap)

    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.set_label("GAUC", fontsize=10)
    cb.outline.set_linewidth(1.0)
    fig.tight_layout()

    save_path = os.path.join(out_dir, f"fig{fig_no}_bls_heatmap_{ds_name}.{fmt}")
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Figure saved] {save_path}")

    _analyze(ds_name, mat, groups, layers)


def _analyze(ds_name, mat, groups, layers):
    """控制台分析: 最优格 / 行均值(组数) / 列均值(层数) / 边际收益 / 过复杂区。
    mat 形状为 (组数, 层数)。"""
    print("\n" + "=" * 60)
    print(f"{ds_name}: 组数(行) × 层数(列) 分析")
    print("=" * 60)

    wi, li = np.unravel_index(np.argmax(mat), mat.shape)
    print(f"  最佳: 组数={groups[wi]}, 层数={layers[li]}, GAUC={mat[wi, li]:.6f}")
    print(f"  取值范围: {mat.min():.6f} ~ {mat.max():.6f} "
          f"(跨度 {mat.max() - mat.min():.6f})")

    row_mean = mat.mean(axis=1)     # 每个组数在 5 个层数上的均值
    col_mean = mat.mean(axis=0)     # 每个层数在 4 个组数上的均值
    print(f"  最佳组数(按平均): {groups[int(np.argmax(row_mean))]}")
    print(f"  最佳层数(按平均): {layers[int(np.argmax(col_mean))]}")

    print("\n  各组数平均 GAUC / 相对 G=2 的边际收益:")
    base = row_mean[0]
    for w, m in zip(groups, row_mean):
        print(f"    {w:<8}: {m:.6f}  Δvs G=2={m - base:+.6f}")

    print("\n  各层数平均 GAUC:")
    for l, m in zip(layers, col_mean):
        print(f"    L={l}: {m:.6f}")

    if mat.shape[0] >= 3 and mat.shape[1] >= 3:
        corner = mat[-1, -1]
        print(f"\n  右下角(最复杂, {groups[-1]} × L={layers[-1]}): {corner:.6f} "
              f"({'低于最佳' if corner < mat.max() else '仍是最佳'})")
        print(f"  与最佳差距: {mat.max() - corner:+.6f}")


def main():
    parser = argparse.ArgumentParser(description="BLS layers × groups GAUC heatmaps")
    parser.add_argument("--out_dir", type=str, default="./analysis_output",
                        help="Output directory for the two heatmaps")
    parser.add_argument("--format", type=str, default="pdf", choices=["pdf", "png", "svg"],
                        help="Output figure format (default: pdf vector)")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    print("=" * 60)
    print("BLS Layers × Groups (GAUC)")
    print("=" * 60)

    # dict 插入顺序决定图号: 图1 = Taobao-MM (红), 图2 = MicroLens (蓝)
    for fig_no, (ds_name, entry) in enumerate(DATASETS.items(), start=1):
        print(f"\n[图 {fig_no}] {ds_name}  (cmap={entry['cmap']})")
        assert len(entry["gauc"]) == len(entry["layers"]), \
            f"{ds_name}: gauc 行数必须等于层数"
        assert all(len(r) == len(entry["groups"]) for r in entry["gauc"]), \
            f"{ds_name}: gauc 列数必须等于组数"
        plot_dataset(args.out_dir, ds_name, entry, args.format, fig_no=fig_no)

    print("\nDone.")


if __name__ == "__main__":
    main()
