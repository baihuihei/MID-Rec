"""
λ / T 参数敏感性：4 张图, 按数据集分组
  图 1: Taobao-MM          λ 扫参  (Tail 左轴 / Cold 右轴)
  图 2: Taobao-MM          T 扫参
  图 3: MicroLens_1M_MMCTR λ 扫参
  图 4: MicroLens_1M_MMCTR T 扫参

每张图同一数据集内: Tail GAUC 走左轴(蓝), Cold GAUC 走右轴(红), 并列柱。
坐标轴刻度颜色与柱色一致: 蓝字读左轴, 红字读右轴。

数据已固化在下方 DATA 区, 无需外部文件。

用法:
  python distill_sweep_plot.py --out_dir /root/autodl-fs/log-总/analysis/output
  (加 --png 额外输出 PNG 预览)

输出 (4 个独立 PDF):
  fig1_Taobao-MM_lambda.pdf / fig2_Taobao-MM_temp.pdf
  fig3_MicroLens_1M_MMCTR_lambda.pdf / fig4_MicroLens_1M_MMCTR_temp.pdf
"""
import os
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MultipleLocator
from matplotlib.patches import Patch

# ==================================================================
#  DATA 区 —— 两个数据集各一套 λ / T 扫参结果
# ==================================================================
DATASET_ORDER = ("Taobao-MM", "MicroLens_1M_MMCTR")   # 第0个走左轴, 第1个走右轴

DATA = {
    "Taobao-MM": {
        "lambda_sweep": {
            "fixed_temperature": 1.0,
            "points": [
                {"x": 0.1, "tail": 0.589410, "cold": 0.587166},
                {"x": 0.3, "tail": 0.589469, "cold": 0.589469},
                {"x": 0.5, "tail": 0.589507, "cold": 0.587568},
                {"x": 0.7, "tail": 0.589345, "cold": 0.586604},
                {"x": 1.0, "tail": 0.589569, "cold": 0.587507},
            ],
        },
        "temperature_sweep": {
            "fixed_lambda": 0.1,
            "points": [
                {"x": 0.2, "tail": 0.589581, "cold": 0.587200},
                {"x": 0.8, "tail": 0.589151, "cold": 0.586100},
                {"x": 1.0, "tail": 0.589173, "cold": 0.585834},
                {"x": 1.2, "tail": 0.589525, "cold": 0.587173},
                {"x": 1.5, "tail": 0.589250, "cold": 0.586735},
            ],
        },
    },
    "MicroLens_1M_MMCTR": {
        "lambda_sweep": {
            "fixed_temperature": 1.0,
            "points": [
                {"x": 0.1, "tail": 0.878913, "cold": 0.846928},
                {"x": 0.3, "tail": 0.883546, "cold": 0.845921},
                {"x": 0.5, "tail": 0.853755, "cold": 0.799094},
                {"x": 0.7, "tail": 0.833642, "cold": 0.811178},
                {"x": 1.0, "tail": 0.836937, "cold": 0.767120},
            ],
        },
        "temperature_sweep": {
            "fixed_lambda": 0.1,
            "points": [
                {"x": 0.2, "tail": 0.832921, "cold": 0.806143},
                {"x": 0.8, "tail": 0.884713, "cold": 0.882679},
                {"x": 1.0, "tail": 0.836937, "cold": 0.767120},
                {"x": 1.2, "tail": 0.869097, "cold": 0.828802},
                {"x": 1.5, "tail": 0.852691, "cold": 0.821752},
            ],
        },
    },
}

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "axes.edgecolor": "#555555",
    "axes.linewidth": 0.9,
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "figure.dpi": 120,
})


def _num(v):
    """None / 空 → nan"""
    return np.nan if v is None else float(v)


def _set_yaxis_4dp(ax, lo, hi, target=4, min_ticks=0):
    """y 轴刻度标签统一 4 位小数。

    4 位小数只能分辨到 1e-4，因此步长不低于 1e-4（否则会出现重复刻度）。
    当 min_ticks > 0 时，若当前范围容纳不下这么多刻度，则向外扩展 y 轴范围
    （每次扩半个步长）直到满足要求。
    （数据本身仍按原始精度绘制，只是刻度/标签显示 4 位）
    """
    span = max(abs(hi - lo), 1e-9)
    base = 10.0 ** np.floor(np.log10(span / max(target, 1)))
    step = base * 10.0
    for m in (1.0, 2.0, 2.5, 5.0, 10.0):
        if span / (base * m) <= target * 1.6:
            step = base * m
            break
    step = max(step, 1e-4)

    if min_ticks:
        for _ in range(200):
            n_ticks = int(np.floor(hi / step) - np.ceil(lo / step)) + 1
            if n_ticks >= min_ticks:
                break
            lo -= step / 2.0
            hi += step / 2.0

    ax.set_ylim(lo, hi)
    ax.yaxis.set_major_locator(MultipleLocator(step))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.4f"))


# 同一数据集内: Tail 走左轴(蓝), Cold 走右轴(红)
SERIES = [
    ("tail", "Tail GAUC", "#1f77b4", "left"),     # 蓝, 左轴
    ("cold", "Cold GAUC", "#d62728", "right"),    # 红, 右轴
]


def _dataset_sweep_fig(ds, sweep_key, xlabel, title, subtitle,
                       out_dir, stem, with_png):
    """单个数据集的 λ / T 扫参: Tail 左轴 + Cold 右轴 并列柱状图。

    同一个数据集内 Tail / Cold 量级相近, 分两轴只是为了让两组柱各自
    占满纵向空间、互不遮挡; 刻度颜色与柱色一致, 读数看对应颜色的轴。
    """
    pts = DATA[ds][sweep_key]["points"]
    xs = [p["x"] for p in pts]
    x = np.arange(len(xs))
    width = 0.36
    shift = width / 2 + 0.02

    fig, axL = plt.subplots(figsize=(8.4, 5.2))
    axR = axL.twinx()
    ax_of = {"left": axL, "right": axR}

    handles = []
    for key, label, color, side in SERIES:
        ax = ax_of[side]
        dx = -shift if side == "left" else shift
        vals = np.array([_num(p.get(key)) for p in pts])
        ax.bar(x + dx, vals, width, color=color, alpha=0.88,
               edgecolor="white", linewidth=0.9, zorder=3)

        fv = vals[np.isfinite(vals)]
        if fv.size:
            lo, hi = float(fv.min()), float(fv.max())
            span = max(hi - lo, 1e-5)
            _set_yaxis_4dp(ax, lo - span * 0.45, hi + span * 0.45)

        ax.set_ylabel(label, color=color, fontsize=11)
        ax.tick_params(axis="y", colors=color)
        handles.append(Patch(facecolor=color, edgecolor="white", label=label))

    # 只保留两根 y 轴, 左右 spine 各染成对应颜色
    axL.spines["top"].set_visible(False)
    axR.spines["top"].set_visible(False)
    axL.spines["right"].set_visible(False)
    axR.spines["left"].set_visible(False)
    axL.spines["left"].set_color("#1f77b4")
    axR.spines["right"].set_color("#d62728")

    axL.set_xticks(x)
    axL.set_xticklabels([f"{v:g}" for v in xs], fontsize=10.5)
    axL.set_xlabel(xlabel)
    axL.set_title(title, pad=22)
    axL.text(0.5, 1.015, subtitle, transform=axL.transAxes,
             ha="center", va="bottom", fontsize=9.5, color="#666666")
    axL.grid(True, axis="y", linestyle="--", alpha=0.4, zorder=0)
    axL.set_axisbelow(True)
    axL.legend(handles=handles, frameon=False, fontsize=10,
               ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.13))

    fig.tight_layout()
    _save(fig, out_dir, stem, with_png)


def _save(fig, out_dir, stem, with_png):
    os.makedirs(out_dir, exist_ok=True)
    pdf = os.path.join(out_dir, f"{stem}.pdf")
    fig.savefig(pdf, bbox_inches="tight")
    print(f"[Saved] {pdf}")
    if with_png:
        png = os.path.join(out_dir, f"{stem}.png")
        fig.savefig(png, dpi=200, bbox_inches="tight")
        print(f"[Saved] {png}")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(
        description="λ / T 参数敏感性 -> 4 张图 (按数据集分组, Tail/Cold 双轴)")
    ap.add_argument("--out_dir", type=str, default="./analysis_output")
    ap.add_argument("--png", action="store_true", help="额外输出 PNG 预览")
    args = ap.parse_args()

    sweeps = [
        dict(key="lambda_sweep", prefix="lambda",
             xlabel=r"$\lambda$  (kl_loss_weight)", xsym=r"$\lambda$",
             fixed_key="fixed_temperature", fixed_prefix=r"fixed $T$"),
        dict(key="temperature_sweep", prefix="temp",
             xlabel=r"$T$  (kl_temperature)", xsym=r"$T$",
             fixed_key="fixed_lambda", fixed_prefix=r"fixed $\lambda$"),
    ]

    # 按数据集分组: 图1/2 = Taobao-MM (λ, T), 图3/4 = MicroLens (λ, T)
    fig_no = 1
    for ds in DATASET_ORDER:
        for sw in sweeps:
            fixed = DATA[ds][sw["key"]].get(sw["fixed_key"], "n/a")
            subtitle = f"{sw['fixed_prefix']} = {fixed}"
            title = f"{ds}: Tail / Cold GAUC vs {sw['xsym']}"
            stem = f"fig{fig_no}_{ds}_{sw['prefix']}"
            _dataset_sweep_fig(ds, sw["key"], sw["xlabel"], title, subtitle,
                               args.out_dir, stem, args.png)
            fig_no += 1


if __name__ == "__main__":
    main()
