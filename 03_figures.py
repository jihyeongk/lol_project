"""

실행: lol_project 폴더에서 (02_train_eval.py 실행 후)
    python 03_figures.py
"""

import argparse
import os
import pickle
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from matplotlib import font_manager

warnings.filterwarnings("ignore")

# ---- 한글 글꼴 (Windows: 맑은 고딕, Mac: 애플고딕, 그 외: Noto/나눔) ----
_available = {f.name for f in font_manager.fontManager.ttflist}
for name in ["Malgun Gothic", "AppleGothic", "Noto Sans CJK KR", "NanumGothic", "Noto Sans CJK JP"]:
    if name in _available:
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
POS_COLOR = {"TOP": "#257de0", "JUNGLE": "#f47230", "MIDDLE": "#00b894",
             "BOTTOM": "#6a4ce2", "UTILITY": "#ec4647"}

POSITIONS = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"]
POS_KO = {"TOP": "탑", "JUNGLE": "정글", "MIDDLE": "미드", "BOTTOM": "원딜", "UTILITY": "서포터"}
FEAT_KO = {
    "gold_diff": "골드 차이", "xp_diff": "경험치 차이", "cs_diff": "CS 차이",
    "dmg_dealt_diff": "준 데미지 차이", "dmg_taken_diff": "받은 피해 차이",
    "prox_top_diff": "적 탑 인접률 차이", "prox_mid_diff": "적 미드 인접률 차이",
    "ward_placed_diff": "와드 설치 차이", "ward_kill_diff": "와드 제거 차이",
}


    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color("#bbbbbb")
    ax.set_axisbelow(True)


def save(fig, out, name):
    plt.close(fig)
    print("  저장:", name)


def fig1(res, out):
    for ax, pos in zip(axes, POSITIONS):
        style(ax)
    h, l = axes[0].get_legend_handles_labels()
    save(fig, out, "fig1_performance.png")


def fig2(dlt, out):
    save(fig, out, "fig2_delta_vs_C.png")


def fig3(pred, out):
        for pos in POSITIONS:
            d["bin"] = pd.qcut(d.pred_ridge.rank(method="first"), 10, labels=False)
            g = d.groupby("bin").agg(p=("pred_ridge", "mean"), y=("y", "mean"))
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        style(ax)
        ax.grid(axis="x", color=GRID)
    save(fig, out, "fig3_pred_vs_actual.png")

    for ax, pos in zip(axes, POSITIONS):
    fig.tight_layout()


    ex = shap.TreeExplainer(m)
    # 대칭화한 예측 (f(x) - f(-x)) / 2 에 맞춰 SHAP 값도 같은 방식으로 계산
    return (ex.shap_values(X) - ex.shap_values(-X)) / 2


    for ax, pos in zip(axes, POSITIONS):
    fig.tight_layout()

    edges = [-np.inf, -3000, -1000, 1000, 3000, np.inf]
        d["bin"] = pd.cut(d.dmg_taken_diff, edges, labels=False)
            g = d[mask].groupby("bin").y.agg(["mean", "sem", "count"]).reindex(range(5))
        ax.set_xticks(x, labels, fontsize=9)
        style(ax)

    """예측 골드 차이 변화 10분위별 실제 승률"""
        for pos in POSITIONS:
            d["bin"] = pd.qcut(d.pred_ridge.rank(method="first"), 10, labels=False) + 1
        style(ax)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--data", default=os.path.join("data", "processed"))
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    res = pd.read_csv(os.path.join(args.results, "results.csv"))
    dlt = pd.read_csv(os.path.join(args.results, "delta_vs_C.csv"))
    coef = pd.read_csv(os.path.join(args.results, "ridge_coef.csv"))
    pred = pd.read_csv(os.path.join(args.results, "pred_test.csv"))
    with open(os.path.join(args.results, "models.pkl"), "rb") as f:
        models = pickle.load(f)
    test_ids = set(pred.matchId)
    for pos in POSITIONS:
        d = pd.read_csv(os.path.join(args.data, f"{pos}.csv"))

    fig1(res, args.out)
    fig2(dlt, args.out)
    fig3(pred, args.out)
    print(f"저장 위치: {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
