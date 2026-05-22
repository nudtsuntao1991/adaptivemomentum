# plot.py  (放在 CIFAR/ 根目录，直接：python plot.py)
# ✅ 曲线名字重新命名：LABEL_MODE / USER_LABELS
# ✅ EMA 平滑可开关：USE_EMA / EMA_ALPHA
# ✅ 网格更密：开启 minor ticks + minor grid（GRID_DENSE / MINOR_SUBDIV）
# ✅ 论文风格对齐：rcParams + 线宽/字号/legend/ticks（PAPER_STYLE）

import os
import glob
from collections import defaultdict

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


# ===================== 配置区（你主要改这里） =====================
HERE = os.path.dirname(os.path.abspath(__file__))

LOGDIR = os.path.join(HERE, "visiontrans")   # CIFAR/logs
PLOT_TAG = "test_acc_top1"                 # "test_acc_top1","test_acc_top5","train_loss","test_loss","lr"

MAX_RUNS = 4
OUTDIR = os.path.join(HERE, "plots")
OUTFILE = None

ALGORITHM_FILTER = []  # 例如 ["SGDM","HBAdp"]；空=不过滤

# ===== EMA 平滑（可开关）=====
USE_EMA = True
EMA_ALPHA = 0.8

# ===== 曲线命名（重点）=====
LABEL_MODE = "alg_theta"

USER_LABELS = {
  "data-CIFAR10_model-VisionTransformerCIFAR_lr-0.0005_theta-0.9_zeta-0.99_alg-QHMAdam":  "QHMAdam",
  "data-CIFAR10_model-VisionTransformerCIFAR_lr-0.0005_theta-0.9_zeta-0.99_alg-LION":  "LION",
  "data-CIFAR10_model-VisionTransformerCIFAR_lr-0.0005_theta-0.9_zeta-0.999_alg-ADAMW":  "Adam",
  "data-CIFAR10_model-VisionTransformerCIFAR_lr-0.0005_theta-0.9_zeta-0.99_alg-Ada2m": "Ada$^2$m"
}


# USER_LABELS = {
#   "data-CIFAR10_model-PreActResNet_lr-0.1_theta-0.9_zeta-0.99_alg-ASHB":  "ASHB",
#   "data-CIFAR10_model-PreActResNet_lr-0.1_theta-0.9_zeta-0.99_alg-SGDM":  "SGDM",
#   "data-CIFAR10_model-PreActResNet_lr-0.1_theta-0.9_zeta-0.7_alg-QHM":  "QHM",
#   "data-CIFAR10_model-PreActResNet_lr-0.003_theta-0.9_zeta-0.99_alg-QHMAdam":  "QHMAdam",
#   "data-CIFAR10_model-PreActResNet_lr-0.003_theta-0.9_zeta-0.99_alg-LION":  "LION",
#   "data-CIFAR10_model-PreActResNet_lr-0.003_theta-0.9_zeta-0.999_alg-ADAMW":  "Adam",
#   "data-CIFAR10_model-PreActResNet_lr-0.003_theta-0.9_zeta-0.99_alg-Ada2m": "Ada$^2$m"
# }

# USER_LABELS = {
#   "data-CIFAR10_model-PreActResNet_lr-0.1_theta-0.9_zeta-0.99_alg-ASHB":  "ASHB(0.1)",
#   "data-CIFAR10_model-PreActResNet_lr-0.3_theta-0.9_zeta-0.99_alg-ASHB":  "ASHB(0.3)",
#   "data-CIFAR10_model-PreActResNet_lr-0.01_theta-0.9_zeta-0.99_alg-ASHB":  "ASHB(0.01)",
#   "data-CIFAR10_model-PreActResNet_lr-0.1_theta-0.9_zeta-0.99_alg-SGDM":  "SGDM(0.1)",
#   "data-CIFAR10_model-PreActResNet_lr-0.3_theta-0.9_zeta-0.99_alg-SGDM":  "SGDM(0.3)",
#   "data-CIFAR10_model-PreActResNet_lr-0.01_theta-0.9_zeta-0.99_alg-SGDM":  "SGDM(0.01)",
#   "data-CIFAR10_model-PreActResNet_lr-0.1_theta-0.9_zeta-0.7_alg-QHM":  "QHM(0.1)",
#   "data-CIFAR10_model-PreActResNet_lr-0.3_theta-0.9_zeta-0.7_alg-QHM":  "QHM(0.3)",
#   "data-CIFAR10_model-PreActResNet_lr-0.01_theta-0.9_zeta-0.7_alg-QHM":  "QHM(0.01)"
# }


# ===== 风格对齐（你要的“和目标图风格一致”主要改这里）=====
PAPER_STYLE = True

FIGSIZE = (4.8, 3.0)     # 论文常见比例；按需改
SAVE_DPI = 300

GRID_ON = True
GRID_DENSE = True         # ✅ True = 开启 minor grid 更密
MINOR_SUBDIV = 4          # ✅ 主刻度之间细分多少份（越大越密）

LEGEND_FRAME = True       # True=legend有边框；False=无边框（按目标图改）
LEGEND_LOC = "upper right"

TICKS_IN = True           # ticks 是否朝内
SHOW_TOP_RIGHT_TICKS = False  # 目标图若四边都有tick，改 True

# ================================================================


def apply_style():
    if not PAPER_STYLE:
        return
    mpl.rcParams.update({
        "font.size": 12,
        "axes.labelsize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 10,

        "lines.linewidth": 2.0,
        "axes.linewidth": 1.0,

        "xtick.direction": "in" if TICKS_IN else "out",
        "ytick.direction": "in" if TICKS_IN else "out",
        "xtick.major.size": 5,
        "ytick.major.size": 5,
        "xtick.minor.size": 3,
        "ytick.minor.size": 3,
    })


def ema_smooth(y: np.ndarray, alpha: float) -> np.ndarray:
    if y.size == 0:
        return y
    alpha = float(alpha)
    alpha = max(0.0, min(1.0, alpha))
    out = np.empty_like(y, dtype=float)
    out[0] = float(y[0])
    for i in range(1, len(y)):
        out[i] = alpha * float(y[i]) + (1.0 - alpha) * out[i - 1]
    return out


def find_event_files(logdir: str):
    patterns = [
        os.path.join(logdir, "**", "events.out.tfevents.*"),
        os.path.join(logdir, "**", "*.tfevents.*"),
    ]
    files = []
    for p in patterns:
        files.extend(glob.glob(p, recursive=True))
    return sorted(set(files))


def get_run_dir_from_eventfile(event_path: str):
    """向上找最近的包含 'alg-' 的目录作为 run_dir"""
    d = os.path.dirname(event_path)
    while True:
        base = os.path.basename(d.rstrip("/"))
        if "alg-" in base:
            return d
        parent = os.path.dirname(d)
        if parent == d:
            return os.path.dirname(event_path)
        d = parent


def group_event_files_by_run(event_files):
    runs = defaultdict(list)
    for f in event_files:
        run_dir = get_run_dir_from_eventfile(f)
        runs[run_dir].append(f)
    for run_dir in runs:
        runs[run_dir].sort(key=lambda x: os.path.getmtime(x))
    return runs


def parse_run_name(base: str):
    """
    解析形如：lr-0.1_theta-0.95_zeta-0.2_alg-SGDM
    返回 dict: {"lr": "...", "theta": "...", "zeta": "...", "alg": "..."}
    """
    info = {}
    parts = base.split("_")
    for p in parts:
        if p.startswith("lr-"):
            info["lr"] = p.split("lr-")[-1]
        elif p.startswith("theta-"):
            info["theta"] = p.split("theta-")[-1]
        elif p.startswith("zeta-"):
            info["zeta"] = p.split("zeta-")[-1]
        elif p.startswith("alg-"):
            info["alg"] = p.split("alg-")[-1]
    return info


def make_label(run_dir: str) -> str:
    """
    曲线名字优先级：
    1) USER_LABELS[目录名]（手工指定）
    2) LABEL_MODE 自动生成
    """
    base = os.path.basename(run_dir.rstrip("/"))

    if base in USER_LABELS:
        return USER_LABELS[base]

    info = parse_run_name(base)
    alg = info.get("alg", base)
    lr = info.get("lr", None)
    theta = info.get("theta", None)
    zeta = info.get("zeta", None)

    if LABEL_MODE == "alg":
        return alg
    if LABEL_MODE == "alg_theta":
        return f"{alg}" if theta is not None else alg
    if LABEL_MODE == "alg_lr_theta":
        if lr is not None and theta is not None:
            return f"{alg}(lr={lr})"
        return alg
    if LABEL_MODE == "full":
        chunks = []
        if lr is not None:
            chunks.append(f"lr={lr}")
        if theta is not None:
            chunks.append(f"")
        if zeta is not None:
            chunks.append(f"")
        inside = ",".join(chunks)
        return f"{alg}({inside})" if inside else alg

    return alg


def load_scalar_from_run(event_files, tag):
    step_to_val = {}
    for f in event_files:
        ea = EventAccumulator(f, size_guidance={"scalars": 0})
        ea.Reload()
        available = set(ea.Tags().get("scalars", []))
        if tag not in available:
            continue
        for e in ea.Scalars(tag):
            step_to_val[int(e.step)] = float(e.value)
    if not step_to_val:
        return None
    steps = np.array(sorted(step_to_val.keys()), dtype=int)
    vals = np.array([step_to_val[s] for s in steps], dtype=float)
    return steps, vals


def list_scalar_tags(event_files):
    tags = set()
    for f in event_files:
        ea = EventAccumulator(f, size_guidance={"scalars": 0})
        ea.Reload()
        tags.update(ea.Tags().get("scalars", []))
    return sorted(tags)


def main():
    apply_style()

    os.makedirs(OUTDIR, exist_ok=True)
    out_path = OUTFILE or os.path.join(
        OUTDIR,
        f"{PLOT_TAG}_multi_runs" + (f"_ema{EMA_ALPHA}" if USE_EMA else "") + ".png"
    )

    event_files = find_event_files(LOGDIR)
    if not event_files:
        raise FileNotFoundError(
            f"No tfevents found under: {LOGDIR}\n"
            f"你可以验证：find {LOGDIR} -name 'events.out.tfevents.*' | head"
        )

    runs = group_event_files_by_run(event_files)
    run_items = sorted(runs.items(), key=lambda kv: kv[0])

    # 过滤（可选）
    filtered = []
    for run_dir, files in run_items:
        base = os.path.basename(run_dir.rstrip("/"))
        info = parse_run_name(base)
        alg = info.get("alg", None)
        if ALGORITHM_FILTER and (alg not in ALGORITHM_FILTER):
            continue
        filtered.append((run_dir, files))

    if not filtered:
        filtered = [(rd, fs) for rd, fs in run_items]

    if MAX_RUNS and MAX_RUNS > 0:
        filtered = filtered[:MAX_RUNS]

    fig, ax = plt.subplots(figsize=FIGSIZE)

    plotted = 0
    name_count = defaultdict(int)

    print(f"[INFO] LOGDIR   = {LOGDIR}")
    print(f"[INFO] PLOT_TAG = {PLOT_TAG}")
    print(f"[INFO] LABEL_MODE = {LABEL_MODE}")
    print(f"[INFO] USE_EMA  = {USE_EMA} (alpha={EMA_ALPHA})")
    print("[INFO] Runs:")

    for run_dir, files in filtered:
        label = make_label(run_dir)

        data = load_scalar_from_run(files, PLOT_TAG)
        if data is None:
            avail = list_scalar_tags(files)
            print(f" - {label:25s}  ❌ no tag '{PLOT_TAG}'  dir={run_dir}")
            print(f"   available tags: {avail}")
            continue

        x, y = data
        y_plot = ema_smooth(y, EMA_ALPHA) if USE_EMA else y

        # 若名字重复，加后缀
        name_count[label] += 1
        show_label = label if name_count[label] == 1 else f"{label}#{name_count[label]}"

        ax.plot(x, y_plot, label=show_label)
        plotted += 1
        print(f" - {show_label:25s}  ✅ points={len(x):4d}  dir={run_dir}")

    if plotted == 0:
        raise RuntimeError(f"没有任何 run 包含 tag '{PLOT_TAG}'。")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Test Accucracy")
    # ax.set_ylabel("Training Loss")

    # ticks / 轴风格
    ax.tick_params(which="both",
                   direction="in" if TICKS_IN else "out",
                   top=SHOW_TOP_RIGHT_TICKS,
                   right=SHOW_TOP_RIGHT_TICKS)

    # ✅ 网格更密：major + minor
    if GRID_ON:
        if GRID_DENSE:
            ax.minorticks_on()
            ax.xaxis.set_minor_locator(mticker.AutoMinorLocator(MINOR_SUBDIV))
            ax.yaxis.set_minor_locator(mticker.AutoMinorLocator(MINOR_SUBDIV))

            ax.grid(True, which="major", linestyle="-", linewidth=0.6, alpha=0.35)
            ax.grid(True, which="minor", linestyle="-", linewidth=0.4, alpha=0.15)
        else:
            ax.grid(True, which="major", linestyle="--", linewidth=0.5, alpha=0.6)

    # legend
    ax.legend(loc="upper right",
            bbox_to_anchor=(0.98, 0.85),   # ✅ (x,y) 越接近 1 越靠右上
            frameon=LEGEND_FRAME,
            fancybox=False,
            framealpha=1.0 if LEGEND_FRAME else 0.0,
            borderaxespad=0.4)

    fig.tight_layout()
    fig.savefig(out_path, dpi=SAVE_DPI, bbox_inches="tight")
    plt.close(fig)

    print(f"\n[SAVED] {out_path}")


if __name__ == "__main__":
    main()
