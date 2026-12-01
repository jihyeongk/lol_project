"""
4단계: 그림 만들기 (Readme 3.2.2의 그림 1~7)

실행: lol_project 폴더에서 (02_train_eval.py 실행 후)
    python 03_figures.py
결과: figures/fig1_performance.png ... fig7_winrate.png (그림 5는 fig5_importance.png)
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
from matplotlib.colors import LinearSegmentedColormap

warnings.filterwarnings("ignore")

# ---- 한글 글꼴 (Windows: 맑은 고딕, Mac: 애플고딕, 그 외: Noto/나눔) ----
_available = {f.name for f in font_manager.fontManager.ttflist}
for name in ["Malgun Gothic", "AppleGothic", "Noto Sans CJK KR", "NanumGothic", "Noto Sans CJK JP"]:
    if name in _available:
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False

# ---- 색 (검증된 기본 팔레트) ----
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
C_RIDGE, C_LGBM = "#257de0", "#f47230"
POS_COLOR = {"TOP": "#257de0", "JUNGLE": "#f47230", "MIDDLE": "#00b894",
             "BOTTOM": "#6a4ce2", "UTILITY": "#ec4647"}
NEG, POSC = "#ec4647", "#257de0"
DIVERGE = LinearSegmentedColormap.from_list("div", ["#257de0", "#c9c9c9", "#ec4647"])

POSITIONS = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"]
POS_KO = {"TOP": "탑", "JUNGLE": "정글", "MIDDLE": "미드", "BOTTOM": "원딜", "UTILITY": "서포터"}
FEAT_KO = {
    "gold_diff": "골드 차이", "xp_diff": "경험치 차이", "cs_diff": "CS 차이",
    "dmg_dealt_diff": "준 데미지 차이", "dmg_taken_diff": "받은 피해 차이",
    "prox_top_diff": "적 탑 인접률 차이", "prox_mid_diff": "적 미드 인접률 차이",
    "prox_bot_diff": "적 봇 인접률 차이", "gank_top_diff": "탑 처치 관여 차이",
    "gank_mid_diff": "미드 처치 관여 차이", "gank_bot_diff": "봇 처치 관여 차이",
    "ward_placed_diff": "와드 설치 차이", "ward_kill_diff": "와드 제거 차이",
    "ka_diff": "킬+어시스트 차이",
}
MAIN = {"TOP": "E", "JUNGLE": "G", "MIDDLE": "D", "BOTTOM": "D", "UTILITY": "H"}


def style(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, out, name):
    fig.savefig(os.path.join(out, name), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  저장:", name)


def fig1(res, out):
    """조건별 R2 (Ridge vs LightGBM, 95% 신뢰구간)"""
    fig, axes = plt.subplots(1, 5, figsize=(17, 4), sharey=True)
    for ax, pos in zip(axes, POSITIONS):
        d = res[(res.position == pos) & (res.model != "baseline")]
        conds = list(dict.fromkeys(d.condition))
        x = np.arange(len(conds))
        for i, (model, color) in enumerate([("Ridge", C_RIDGE), ("LightGBM", C_LGBM)]):
            m = d[d.model == model].set_index("condition").loc[conds]
            ax.bar(x + (i - .5) * .38, m.R2, width=.36, color=color, label=model,
                   yerr=[m.R2 - m.R2_lo, m.R2_hi - m.R2], error_kw=dict(ecolor=TEXT2, lw=1, capsize=2))
        ax.axhline(0, color=TEXT2, lw=1, ls="--")
        ax.set_xticks(x, conds)
        ax.set_title(POS_KO[pos], color=TEXT, fontsize=12)
        style(ax)
    axes[0].set_ylabel("$R^2$ (평가 데이터)", color=TEXT)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=10, loc="upper right", ncol=2, bbox_to_anchor=(0.99, 1.08))
    fig.suptitle("그림 1. 조건별 예측 성능 — 점선(0)은 항상 0으로 예측하는 기준선", x=0.01, y=1.08, ha="left", color=TEXT)
    save(fig, out, "fig1_performance.png")


def fig2(dlt, out):
    """기본 조건 C 대비 R2 변화와 95% 신뢰구간"""
    d = dlt[dlt.condition.isin(["D", "E", "F", "G", "H"])].copy()
    d["label"] = d.position.map(POS_KO) + " · " + d.condition
    labels = list(dict.fromkeys(d.label))
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(labels) + 1.2))
    for i, (model, color, off) in enumerate([("Ridge", C_RIDGE, -.15), ("LightGBM", C_LGBM, .15)]):
        m = d[d.model == model].set_index("label").loc[labels]
        y = np.arange(len(labels)) + off
        ax.hlines(y, m.dR2_lo, m.dR2_hi, color=color, lw=2)
        ax.plot(m.dR2, y, "o", color=color, ms=6, label=model, mec="white", mew=1)
    ax.axvline(0, color=TEXT2, lw=1)
    ax.set_yticks(np.arange(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlabel("조건 C 대비 $R^2$ 변화 (오른쪽 = 더 좋아짐)", color=TEXT)
    style(ax)
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("그림 2. 피처 추가 효과 — 선이 0을 걸치면 효과가 확실하지 않음", loc="left", color=TEXT)
    save(fig, out, "fig2_delta_vs_C.png")


def fig3(pred, out):
    """예측값 구간별 실제 평균 (Ridge, 대표 조건)"""
    fig, ax = plt.subplots(figsize=(8, 5))
    for pos in POSITIONS:
        d = pred[pred.position == pos].copy()
        d["bin"] = pd.qcut(d.pred_ridge.rank(method="first"), 10, labels=False)
        g = d.groupby("bin").agg(p=("pred_ridge", "mean"), y=("y", "mean"))
        ax.plot(g.p, g.y, "-o", color=POS_COLOR[pos], lw=2, ms=5, label=POS_KO[pos])
    lim = 1000
    ax.plot([-lim, lim], [-lim, lim], color=TEXT2, lw=1, ls="--", label="완벽한 예측")
    ax.axhline(0, color="#bbbbbb", lw=.8)
    ax.axvline(0, color="#bbbbbb", lw=.8)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xlabel("예측한 골드 차이 변화 (10개 구간의 평균)", color=TEXT)
    ax.set_ylabel("실제 골드 차이 변화 (같은 구간의 평균)", color=TEXT)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("그림 3. 예측값과 실제값 — 점이 점선 위에 있으면 평균적으로 정확", loc="left", color=TEXT)
    style(ax)
    ax.grid(axis="x", color=GRID)
    save(fig, out, "fig3_pred_vs_actual.png")

def fig4(coef, out):
    """Ridge 가중치 (피처 1 표준편차당 골드)"""
    fig, axes = plt.subplots(1, 5, figsize=(19, 4.2))
    for ax, pos in zip(axes, POSITIONS):
        d = coef[(coef.position == pos) & (coef.condition == MAIN[pos])].copy()
        d = d.iloc[np.argsort(np.abs(d.coef_per_sd.to_numpy()))]
        names = [FEAT_KO[f] for f in d.feature]
        colors = [POSC if v >= 0 else NEG for v in d.coef_per_sd]
        ax.barh(names, d.coef_per_sd, color=colors, height=.6)
        for i, v in enumerate(d.coef_per_sd):
            ax.text(v, i, f" {v:+.0f} ", va="center", ha="left" if v >= 0 else "right", fontsize=8, color=TEXT)
        ax.axvline(0, color=TEXT2, lw=1)
        span = np.abs(d.coef_per_sd).max() * 1.45
        ax.set_xlim(-span, span)
        ax.set_title(f"{POS_KO[pos]} (조건 {MAIN[pos]})", color=TEXT, fontsize=11)
        style(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID)
    fig.supxlabel("피처가 1 표준편차 클 때 14→20분 골드 차이 변화 (골드)", color=TEXT2, fontsize=10)
    fig.suptitle("그림 4. Ridge 가중치 — 파랑은 격차를 벌리는 방향, 빨강은 줄이는 방향", x=0.01, ha="left", color=TEXT)
    fig.tight_layout()
    save(fig, out, "fig4_ridge_coef.png")


def shap_values(models, pos, cond, X):
    m = models[(pos, cond)]["lgbm"]
    ex = shap.TreeExplainer(m)
    # 대칭화한 예측 (f(x) - f(-x)) / 2 에 맞춰 SHAP 값도 같은 방식으로 계산
    return (ex.shap_values(X) - ex.shap_values(-X)) / 2


def fig5(models, data, out, n=3000):
    """피처 중요도: 각 피처가 예측을 평균 몇 골드 움직였는가 (LightGBM, SHAP 절댓값 평균)"""
    fig, axes = plt.subplots(1, 5, figsize=(19, 4.2))
    for ax, pos in zip(axes, POSITIONS):
        cols = models[(pos, MAIN[pos])]["cols"]
        X = data[pos][cols].sample(min(n, len(data[pos])), random_state=0)
        sv = shap_values(models, pos, MAIN[pos], X.to_numpy(float))
        imp = pd.Series(np.abs(sv).mean(axis=0), index=[FEAT_KO[c] for c in cols]).sort_values()
        ax.barh(imp.index, imp.values, color=POS_COLOR[pos], height=.6)
        for i, v in enumerate(imp.values):
            ax.text(v, i, f" {v:.0f}", va="center", fontsize=8, color=TEXT)
        ax.set_xlim(0, imp.max() * 1.25)
        ax.set_title(f"{POS_KO[pos]} (조건 {MAIN[pos]})", color=TEXT, fontsize=11)
        style(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID)
    fig.supxlabel("이 피처가 예측을 평균 몇 골드 움직였는가 (LightGBM, SHAP 절댓값 평균)", color=TEXT2, fontsize=10)
    fig.suptitle("그림 5. 피처 중요도 — 막대가 길수록 예측에 큰 영향", x=0.01, ha="left", color=TEXT)
    fig.tight_layout()
    save(fig, out, "fig5_importance.png")

def fig6(top_all, out):
    """탑: 받은 피해 구간별, 딜을 많이 넣은 탑 vs 적게 넣은 탑의 실제 평균 골드 변화"""
    d = top_all.copy()
    edges = [-np.inf, -3000, -1000, 1000, 3000, np.inf]
    labels = ["−3,000 미만\n(훨씬 덜 맞음)", "−3,000~−1,000", "−1,000~1,000\n(비슷)", "1,000~3,000", "3,000 초과\n(훨씬 더 맞음)"]
    d["bin"] = pd.cut(d.dmg_taken_diff, edges, labels=False)
    x = np.arange(5)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for name, mask, color in [("상대보다 딜을 많이 넣은 탑", d.dmg_dealt_diff > 0, C_RIDGE),
                              ("상대보다 딜을 적게 넣은 탑", d.dmg_dealt_diff <= 0, C_LGBM)]:
        g = d[mask].groupby("bin").y.agg(["mean", "sem", "count"]).reindex(range(5))
        ax.errorbar(x, g["mean"], yerr=1.96 * g["sem"], fmt="-o", color=color, lw=2, ms=6,
                    capsize=3, label=name)
    ax.axhline(0, color=TEXT2, lw=1)
    ax.set_xticks(x, labels, fontsize=9)
    ax.set_xlim(-0.3, 4.3)
    ax.set_xlabel("14분까지 받은 피해 차이 (본인 − 상대)", color=TEXT)
    ax.set_ylabel("14→20분 실제 골드 차이 변화 (평균)", color=TEXT)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.set_title("그림 6. 탑의 딜러·탱커 관계 — 두 선이 평행하면 받은 피해의 의미가 같다", loc="left", color=TEXT)
    style(ax)
    save(fig, out, "fig6_top_dependence.png")

def fig7(pred, out):
    """예측 골드 차이 변화 10분위별 실제 승률"""
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for pos in POSITIONS:
        d = pred[pred.position == pos].copy()
        d["bin"] = pd.qcut(d.pred_ridge.rank(method="first"), 10, labels=False) + 1
        w = d.groupby("bin").win.mean() * 100
        ax.plot(w.index, w.values, "-o", color=POS_COLOR[pos], lw=2, ms=5, label=POS_KO[pos])
    ax.axhline(50, color=TEXT2, lw=1, ls="--")
    ax.set_xticks(range(1, 11))
    ax.set_xlim(0.7, 10.3)
    ax.set_xlabel("예측한 골드 차이 변화 구간 (1 = 가장 불리, 10 = 가장 유리)", color=TEXT)
    ax.set_ylabel("실제 승률 (%)", color=TEXT)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("그림 7. 예측한 성장과 실제 승률 (Ridge, 대표 조건)", loc="left", color=TEXT)
    style(ax)
    save(fig, out, "fig7_winrate.png")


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
    # SHAP은 평가 데이터에서 계산한다
    test_ids = set(pred.matchId)
    data = {}
    for pos in POSITIONS:
        d = pd.read_csv(os.path.join(args.data, f"{pos}.csv"))
        data[pos] = d[d.matchId.isin(test_ids)]

    fig1(res, args.out)
    fig2(dlt, args.out)
    fig3(pred, args.out)
    fig4(coef, args.out)
    fig5(models, data, args.out)
    fig6(pd.read_csv(os.path.join(args.data, "TOP.csv")), args.out)
    fig7(pred, args.out)
    print(f"저장 위치: {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
