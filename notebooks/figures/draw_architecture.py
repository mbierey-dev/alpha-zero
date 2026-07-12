#!/usr/bin/env python
"""Drawing-style diagram of the AlphaZero-Chess network (ChessNet).

Highlights tensor dimensionalities, the residual tower, and the two output heads.
Source of truth: src/alpha_net.py and src/encoder_decoder.py
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D

# ----- palette -------------------------------------------------------------
C_INPUT = "#34495e"
C_CONV = "#2980b9"
C_RES = "#16a085"
C_VALUE = "#c0392b"
C_POLICY = "#8e44ad"
C_TEXT = "#2c3e50"
EDGE = "#1b2631"

fig, ax = plt.subplots(figsize=(16, 9))
ax.set_xlim(0, 100)
ax.set_ylim(0, 56)
ax.axis("off")


def box(x, y, w, h, color, title, sub=None, fs_title=12, fs_sub=10,
        text_color="white"):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.15,rounding_size=0.8",
        linewidth=1.6, edgecolor=EDGE, facecolor=color, alpha=0.95))
    cy = y + h / 2 + (1.4 if sub else 0)
    ax.text(x + w / 2, cy, title, ha="center", va="center",
            color=text_color, fontsize=fs_title, fontweight="bold")
    if sub:
        ax.text(x + w / 2, y + h / 2 - 1.6, sub, ha="center", va="center",
                color=text_color, fontsize=fs_sub)


def arrow(x1, y1, x2, y2, color=EDGE, lw=2.0, style="-|>"):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle=style, mutation_scale=18,
        linewidth=lw, color=color, shrinkA=0, shrinkB=0))


def dim_label(x, y, text, color=C_TEXT):
    ax.text(x, y, text, ha="center", va="center", fontsize=10,
            style="italic", color=color)


# ----- title ---------------------------------------------------------------
ax.text(50, 54, "ChessNet — AlphaZero Chess Network",
        ha="center", fontsize=20, fontweight="bold", color=C_TEXT)
ax.text(50, 50.8, "Dual-head residual CNN  ·  ~20 convolutional blocks  ·  policy + value",
        ha="center", fontsize=12, color="#7f8c8d")

y_main = 30          # vertical center of the trunk
h_box = 9

# ----- 1. INPUT ------------------------------------------------------------
box(2, y_main - h_box / 2, 11, h_box, C_INPUT,
    "Board State", "8 × 8 × 22", fs_title=13)
ax.text(7.5, y_main - h_box / 2 - 2.0,
        "22 planes:\n12 pieces · turn\n4 castling · counts\nreps · en-passant",
        ha="center", va="top", fontsize=8.2, color="#566573")

arrow(13.5, y_main, 18, y_main)
dim_label(15.7, y_main + 2.4, "reshape\n22×8×8", color="#7f8c8d")

# ----- 2. CONV BLOCK -------------------------------------------------------
box(18, y_main - h_box / 2, 13, h_box, C_CONV,
    "Conv Block", "Conv 3×3 · BN · ReLU\n22 → 256", fs_title=13, fs_sub=9.5)
dim_label(24.5, y_main + h_box / 2 + 2.3, "256 × 8 × 8")

arrow(31, y_main, 35.5, y_main)

# ----- 3. RESIDUAL TOWER ---------------------------------------------------
res_x, res_w = 35.5, 26
# stacked shadow boxes to imply a tower of 19
for i, off in enumerate([2.4, 1.2, 0.0]):
    ax.add_patch(FancyBboxPatch(
        (res_x + off, y_main - h_box / 2 + off), res_w, h_box,
        boxstyle="round,pad=0.15,rounding_size=0.8",
        linewidth=1.6, edgecolor=EDGE, facecolor=C_RES,
        alpha=0.45 + 0.22 * i))
ax.text(res_x + res_w / 2 + 1.2, y_main + 2.4, "19 × Residual Block",
        ha="center", va="center", color="white", fontsize=13.5,
        fontweight="bold")
ax.text(res_x + res_w / 2 + 1.2, y_main - 1.1,
        "[ Conv 3×3 · BN · ReLU ] × 2",
        ha="center", va="center", color="white", fontsize=9.5)
ax.text(res_x + res_w / 2 + 1.2, y_main - 3.3, "256 → 256   + skip",
        ha="center", va="center", color="white", fontsize=9.5)

# curved skip-connection arrow on top of the tower
ax.add_patch(FancyArrowPatch(
    (res_x + 4, y_main + h_box / 2 + 0.5),
    (res_x + res_w - 2, y_main + h_box / 2 + 0.5),
    connectionstyle="arc3,rad=-0.45", arrowstyle="-|>",
    mutation_scale=15, linewidth=1.8, color="#0e6655"))
ax.text(res_x + res_w / 2 + 1.2, y_main + h_box / 2 + 5.2,
        "identity skip connection", ha="center", fontsize=9,
        style="italic", color="#0e6655")

dim_label(res_x + res_w / 2 + 1.2, y_main - h_box / 2 - 2.2,
          "256 × 8 × 8  (spatial size preserved)")

# split point
split_x = res_x + res_w + 4.5
arrow(res_x + res_w + 2.5, y_main, split_x, y_main)
ax.add_patch(plt.Circle((split_x, y_main), 0.55, color=EDGE, zorder=5))

# ----- 4a. POLICY HEAD (top) ----------------------------------------------
py = 43
arrow(split_x, y_main, split_x, py, lw=2.2)
arrow(split_x, py, 73.5, py)
box(73.5, py - 4.2, 14, 8.4, C_POLICY,
    "Policy Head", "Conv 1×1 → 128\nFC 8192 → 4672\nLogSoftmax→softmax",
    fs_title=12.5, fs_sub=9)
arrow(87.5, py, 92, py)
box(92, py - 3.2, 7.4, 6.4, "#6c3483", "p", "4672", fs_title=14, fs_sub=10)
ax.text(99.6, py + 5.3, "= 8×8×73 moves\n(56 queen + 8 knight\n+ 9 underpromo)",
        ha="right", va="bottom", fontsize=8.2, color="#566573")

# ----- 4b. VALUE HEAD (bottom) --------------------------------------------
vy = 17
arrow(split_x, y_main, split_x, vy, lw=2.2)
arrow(split_x, vy, 73.5, vy)
box(73.5, vy - 4.2, 14, 8.4, C_VALUE,
    "Value Head", "Conv 1×1 → 1\nFC 64 → 64 → 1\ntanh",
    fs_title=12.5, fs_sub=9)
arrow(87.5, vy, 92, vy)
box(92, vy - 3.2, 7.4, 6.4, "#922b21", "v", "scalar", fs_title=14, fs_sub=10)
ax.text(95.7, vy - 5.3, "win prob ∈ [-1, 1]",
        ha="center", va="top", fontsize=8.2, color="#566573")

# ----- legend --------------------------------------------------------------
legend = [
    ("Input encoding", C_INPUT),
    ("Conv block", C_CONV),
    ("Residual tower (×19)", C_RES),
    ("Policy head", C_POLICY),
    ("Value head", C_VALUE),
]
handles = [Line2D([0], [0], marker="s", color="w", markerfacecolor=c,
                  markersize=13, label=l) for l, c in legend]
ax.legend(handles=handles, loc="lower center", ncol=5, frameon=False,
          fontsize=10, bbox_to_anchor=(0.5, -0.02))

plt.tight_layout()
for ext in ("png", "svg"):
    out = f"notebooks/figures/chessnet_architecture.{ext}"
    plt.savefig(out, dpi=200, bbox_inches="tight",
                facecolor="white" if ext == "png" else "none")
    print("wrote", out)
