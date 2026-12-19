"""Extra report figures in the presentation's style (slate/red/green on #FAFAFA).
Numbers are the ones stated on slides 18-19; the data file reproduces the partisan
and certainty values (Control 22/17/11 pp; 8/11/15 %).
Run: uv run --no-project --with matplotlib python report/make_extra_figs.py
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).parent / "figures"
SLATE, RED, GREEN, BG, INK, GRID = "#64748B", "#DC2626", "#059669", "#FAFAFA", "#1F2937", "#E5E7EB"
ARMS = ["Control", "Arm A\n(red flags)", "Arm B\n(red + green)"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": "#9CA3AF",
                     "axes.labelcolor": "#4B5563", "xtick.color": INK, "ytick.color": "#4B5563"})


def style(ax, ylabel):
    ax.set_facecolor(BG)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.set_ylabel(ylabel)
    ax.tick_params(length=0)


def arm_bars(ax, vals, fmt, ylabel, title):
    b = ax.bar(ARMS, vals, color=[SLATE, RED, GREEN], width=0.55)
    for r, v in zip(b, vals):
        ax.text(r.get_x() + r.get_width() / 2, v + max(vals) * 0.02, fmt.format(v),
                ha="center", va="bottom", fontweight="bold", color=INK)
    style(ax, ylabel)
    ax.set_ylim(0, max(vals) * 1.25)
    ax.set_title(title, loc="left", fontsize=11.5, color=INK, fontweight="bold")


# Figure A: partisan bias + certainty
fig, ax = plt.subplots(1, 2, figsize=(10.4, 4.2), facecolor=BG)
arm_bars(ax[0], [22, 17, 11], "+{} pp", "Congenial minus opposing (points)",
         "Partisan bias in share rated credible")
arm_bars(ax[1], [8, 11, 15], "{}%", "Ratings of 1 or 6 (%)",
         "Certainty: share of extreme ratings")
fig.tight_layout()
fig.savefig(OUT / "partisan_certainty.png", dpi=200, facecolor=BG)

# Figure B: slow vs fast ratings (within-item median split of response time)
fig, ax = plt.subplots(figsize=(10.4, 4.0), facecolor=BG)
groups = ["Alarming sourced (VA)\nshare credible, all arms", "Fake-sourced (H)\nshare credible, Arm B",
          "Discernment\nArm B (points)"]
slow, fast = [78, 92, 47], [62, 88, 37]
x = range(len(groups))
w = 0.34
b1 = ax.bar([i - w / 2 for i in x], slow, w, color="#334155", label="Slower ratings")
b2 = ax.bar([i + w / 2 for i in x], fast, w, color="#CBD5E1", label="Faster ratings")
for bars in (b1, b2):
    for r in bars:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 1.5, f"{r.get_height():.0f}",
                ha="center", va="bottom", fontweight="bold", color=INK)
ax.set_xticks(list(x), groups)
style(ax, "Percent / points")
ax.set_ylim(0, 108)
ax.legend(frameon=False, loc="upper left", ncol=2)
fig.tight_layout()
fig.savefig(OUT / "slow_fast.png", dpi=200, facecolor=BG)
print("ok")
