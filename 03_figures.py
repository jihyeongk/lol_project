"""
4단계: 그림 만들기 (Readme 3.2의 그림 1~8)

구간별 모델(5→10, 10→14, 14→20, 20→25, 25→30분) 결과를 그린다.
읽기 쉽도록 구간 비교는 표 형태의 색칠 그림(히트맵)에 숫자를 직접 적어 보여 준다.

실행: lol_project 폴더에서 (02_train_eval.py 실행 후)
    python 03_figures.py
결과: figures/fig1_performance.png ... fig8_winrate.png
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
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

warnings.filterwarnings("ignore")

# ---- 한글 글꼴 (Windows: 맑은 고딕, Mac: 애플고딕, 그 외: Noto/나눔) ----
_available = {f.name for f in font_manager.fontManager.ttflist}
for name in ["Malgun Gothic", "AppleGothic", "Noto Sans CJK KR", "NanumGothic", "Noto Sans CJK JP"]:
    if name in _available:
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 11

# ---- 색 ----
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
POS_COLOR = {"TOP": "#257de0", "JUNGLE": "#f47230", "MIDDLE": "#00b894",
             "BOTTOM": "#6a4ce2", "UTILITY": "#ec4647"}
LINE = {"C": "#9c9c9c", "MAIN": "#257de0", "F": "#00b894"}
DIVERGE = LinearSegmentedColormap.from_list("div", ["#ec4647", "#f7f7f7", "#257de0"])  # 빨강(−) ~ 흰색(0) ~ 파랑(+)
SEQ = LinearSegmentedColormap.from_list("seq", ["#f7f7f7", "#a9cdf5", "#257de0", "#0b3d78"])

POSITIONS = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"]
WINDOWS = ["5-10", "10-14", "14-20", "20-25", "25-30"]
WIN_KO = {w: w.replace("-", "→") + "분" for w in WINDOWS}
POS_KO = {"TOP": "탑", "JUNGLE": "정글", "MIDDLE": "미드", "BOTTOM": "원딜", "UTILITY": "서포터"}
FEAT_KO = {
    "gold_diff": "골드 차이", "xp_diff": "경험치 차이", "cs_diff": "CS 차이",
    "dmg_dealt_diff": "준 데미지 차이", "dmg_taken_diff": "받은 피해 차이",
    "prox_top_diff": "적 탑 인접률 차이", "prox_mid_diff": "적 미드 인접률 차이",
    "prox_bot_diff": "적 봇 인접률 차이", "ka_diff": "처치 관여 차이",
    "ward_placed_diff": "와드 설치 차이", "ward_kill_diff": "와드 제거 차이",
}
COND_KO = {"D": "D: +준 데미지", "E": "E: +받은 피해·준 데미지", "F": "F: 골드 제외",
           "G": "G: +인접률·처치 관여", "I": "I: 와드·처치 관여·골드·준 데미지"}
MAIN = {"TOP": "E", "JUNGLE": "G", "MIDDLE": "D", "BOTTOM": "D", "UTILITY": "I"}


def style(ax, grid_axis="y"):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT2, labelsize=10)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, out, name):
    fig.savefig(os.path.join(out, name), dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  저장:", name)


def grid_axes(title, h=4.0):
    """포지션 5개를 2줄(3+2)로 배치하고, 남는 칸은 설명용으로 비워 둔다."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 2 * h + 0.8))
    axes = axes.ravel()
    fig.suptitle(title, x=0.01, ha="left", color=TEXT, fontsize=14)
    return fig, axes[:5], axes[5]


def text_color(rgba):
    r, g, b = rgba[:3]
    return "white" if (0.299 * r + 0.587 * g + 0.114 * b) < 0.5 else TEXT


def heatmap(ax, table, cmap, norm, fmt, bold=None, dim=None):
    """table: index = 행 이름, columns = 구간. 칸마다 숫자를 적는다."""
    vals = table.values.astype(float)
    ax.imshow(vals, cmap=cmap, norm=norm, aspect="auto")
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            if np.isnan(v):
                continue
            weight = "bold" if bold is not None and bold[i, j] else "normal"
            color = text_color(cmap(norm(v)))
            if dim is not None and dim[i, j]:
                color = "#9a9a9a"
            ax.text(j, i, fmt(v), ha="center", va="center", fontsize=10, color=color, fontweight=weight)
    ax.set_xticks(range(len(table.columns)), [WIN_KO[w] for w in table.columns], fontsize=9.5)
    ax.set_yticks(range(len(table.index)), table.index, fontsize=10.5)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-.5, len(table.columns)), minor=True)
    ax.set_yticks(np.arange(-.5, len(table.index)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)


def fig1(res, out):
    """구간별 R2: 기본 조건 C, 대표 조건, 골드 제외 F (Ridge)"""
    fig, axes, spare = grid_axes("그림 1. 구간별 예측 성능 ($R^2$, Ridge, 평가 데이터)", h=3.4)
    x = np.arange(len(WINDOWS))
    ymax = res[res.model == "Ridge"].R2_hi.max() * 1.1
    for ax, pos in zip(axes, POSITIONS):
        d = res[(res.position == pos) & (res.model == "Ridge")]
        for key, cond, label in [("C", "C", "C: 골드+경험치"), ("MAIN", MAIN[pos], "대표 조건"),
                                 ("F", "F", "F: 골드 제외")]:
            m = d[d.condition == cond].set_index("window").loc[WINDOWS]
            ax.fill_between(x, m.R2_lo, m.R2_hi, color=LINE[key], alpha=.15, lw=0)
            ax.plot(x, m.R2, "-o", color=LINE[key], lw=2.2, ms=5, label=label)
        best = d[d.condition == MAIN[pos]].set_index("window").loc[WINDOWS].R2
        ax.annotate(f"{best.max():.3f}", (x[best.values.argmax()], best.max()), xytext=(0, 8),
                    textcoords="offset points", ha="center", fontsize=10, color=LINE["MAIN"], fontweight="bold")
        ax.set_xticks(x, [WIN_KO[w] for w in WINDOWS], fontsize=9.5)
        ax.set_ylim(0, ymax)
        ax.set_title(f"{POS_KO[pos]}  (대표 조건 {MAIN[pos]})", color=TEXT, fontsize=12, loc="left")
        style(ax)
    h, l = axes[0].get_legend_handles_labels()
    spare.axis("off")
    spare.legend(h, l, frameon=False, fontsize=11, loc="center left")
    spare.text(0, 0.15, "띠: 95% 신뢰구간\n숫자: 대표 조건의 최고값", fontsize=10, color=TEXT2, transform=spare.transAxes)
    fig.tight_layout()
    save(fig, out, "fig1_performance.png")


def fig2(dlt, out):
    """기본 조건 C 대비 R2 변화 (Ridge) 히트맵. 굵은 글씨 = 신뢰구간이 0을 넘지 않음(확실한 차이)"""
    d = dlt[(dlt.model == "Ridge") & dlt.condition.isin(["D", "E", "G", "I", "F"])].copy()
    rows = []
    for pos in POSITIONS:
        for c in ["D", "E", "G", "I", "F"]:
            if ((d.position == pos) & (d.condition == c)).any():
                rows.append((pos, c))
    idx = [f"{POS_KO[p]} · {COND_KO[c]}" for p, c in rows]
    val = pd.DataFrame([[d[(d.position == p) & (d.condition == c) & (d.window == w)].dR2.iloc[0] * 100
                         for w in WINDOWS] for p, c in rows], index=idx, columns=WINDOWS)
    sig = np.array([[((r := d[(d.position == p) & (d.condition == c) & (d.window == w)].iloc[0]).dR2_lo > 0)
                     or (r.dR2_hi < 0) for w in WINDOWS] for p, c in rows])
    lim = np.nanmax(np.abs(val.values))
    fig, ax = plt.subplots(figsize=(9.5, 0.48 * len(rows) + 1.6))
    heatmap(ax, val, DIVERGE, TwoSlopeNorm(0, -lim, lim), lambda v: f"{v:+.2f}", bold=sig, dim=~sig)
    for i, (p, c) in enumerate(rows[:-1]):  # 포지션 사이 구분선
        if rows[i + 1][0] != p:
            ax.axhline(i + .5, color="#555555", lw=1.2)
    ax.set_title("그림 2. 기본 조건 C 대비 $R^2$ 변화 (×100, Ridge)\n"
                 "파랑 = 좋아짐, 빨강 = 나빠짐 · 굵은 숫자 = 확실한 차이(95% 신뢰구간이 0을 포함하지 않음)",
                 loc="left", color=TEXT, fontsize=12)
    save(fig, out, "fig2_delta_vs_C.png")


def fig3(pred, out):
    """예측값 구간 평균 vs 실제값 평균 (Ridge, 대표 조건)"""
    fig, axes = plt.subplots(1, 5, figsize=(17, 4.0), sharex=True, sharey=True)
    lim = 800
    for ax, w in zip(axes, WINDOWS):
        ax.plot([-lim, lim], [-lim, lim], color="#bbbbbb", lw=1.2, ls="--", zorder=0)
        for pos in POSITIONS:
            d = pred[(pred.position == pos) & (pred.window == w)].copy()
            d["bin"] = pd.qcut(d.pred_ridge.rank(method="first"), 10, labels=False)
            g = d.groupby("bin").agg(p=("pred_ridge", "mean"), y=("y", "mean"))
            ax.plot(g.p, g.y, "-o", color=POS_COLOR[pos], lw=1.6, ms=3.5, label=POS_KO[pos])
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        ax.set_xticks([-500, 0, 500]); ax.set_yticks([-500, 0, 500])
        ax.set_title(WIN_KO[w], color=TEXT, fontsize=12)
        ax.set_xlabel("예측 평균 (골드)", color=TEXT2, fontsize=10)
        style(ax)
        ax.grid(axis="x", color=GRID)
    axes[0].set_ylabel("실제 평균 (골드)", color=TEXT)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=10.5, loc="upper right", ncol=5, bbox_to_anchor=(0.99, 1.06))
    fig.suptitle("그림 3. 예측값과 실제값 — 점이 점선(완벽한 예측) 위에 있으면 평균적으로 정확",
                 x=0.01, y=1.06, ha="left", color=TEXT, fontsize=14)
    fig.tight_layout()
    save(fig, out, "fig3_pred_vs_actual.png")


def coef_heatmaps(coef, out, cond, name, title):
    """Ridge 가중치 히트맵: 행 = 피처, 열 = 구간, 숫자 = 1 표준편차당 골드"""
    fig, axes, spare = grid_axes(title, h=2.6)
    for ax, pos in zip(axes, POSITIONS):
        c = cond or MAIN[pos]
        t = coef[(coef.position == pos) & (coef.condition == c)].pivot(
            index="feature", columns="window", values="coef_per_sd")[WINDOWS]
        t = t.loc[t.abs().max(axis=1).sort_values(ascending=False).index]
        t.index = [FEAT_KO[f] for f in t.index]
        lim = np.nanmax(np.abs(t.values))
        heatmap(ax, t, DIVERGE, TwoSlopeNorm(0, -lim, lim), lambda v: f"{v:+.0f}")
        ax.set_title(f"{POS_KO[pos]}  (조건 {c})", color=TEXT, fontsize=12, loc="left")
    spare.axis("off")
    spare.text(0, .75, "읽는 법", fontsize=12, color=TEXT, fontweight="bold", transform=spare.transAxes)
    spare.text(0, .2, "숫자: 피처가 1 표준편차 클 때\n구간 동안 골드 차이가 변하는 양(골드)\n\n"
                      "파랑(+) = 격차를 벌리는 방향\n빨강(−) = 격차를 줄이는 방향\n\n"
                      "색 진하기는 포지션 안에서의 상대 크기",
               fontsize=10.5, color=TEXT2, transform=spare.transAxes)
    fig.tight_layout()
    save(fig, out, name)


def shap_values(models, key, X):
    m = models[key]["lgbm"]
    ex = shap.TreeExplainer(m)
    # 대칭화한 예측 (f(x) - f(-x)) / 2 에 맞춰 SHAP 값도 같은 방식으로 계산
    return (ex.shap_values(X) - ex.shap_values(-X)) / 2


def fig6(models, test, out, n=3000):
    """피처 중요도 히트맵 (LightGBM, SHAP 절댓값 평균)"""
    fig, axes, spare = grid_axes("그림 6. 피처 중요도 (LightGBM, 대표 조건)", h=2.6)
    for ax, pos in zip(axes, POSITIONS):
        cols = models[(pos, WINDOWS[0], MAIN[pos])]["cols"]
        t = {}
        for w in WINDOWS:
            d = test[pos][test[pos].window == w]
            X = d[cols].sample(min(n, len(d)), random_state=0)
            t[w] = np.abs(shap_values(models, (pos, w, MAIN[pos]), X.to_numpy(float))).mean(axis=0)
        t = pd.DataFrame(t, index=cols)[WINDOWS]
        t = t.loc[t.max(axis=1).sort_values(ascending=False).index]
        t.index = [FEAT_KO[f] for f in t.index]
        heatmap(ax, t, SEQ, plt.Normalize(0, np.nanmax(t.values)), lambda v: f"{v:.0f}")
        ax.set_title(f"{POS_KO[pos]}  (조건 {MAIN[pos]})", color=TEXT, fontsize=12, loc="left")
    spare.axis("off")
    spare.text(0, .75, "읽는 법", fontsize=12, color=TEXT, fontweight="bold", transform=spare.transAxes)
    spare.text(0, .25, "숫자: 이 피처가 예측을 평균 몇 골드\n움직였는가 (SHAP 절댓값 평균)\n\n"
                       "진할수록 예측에 큰 영향\n방향(+/−)은 그림 4에서 확인",
               fontsize=10.5, color=TEXT2, transform=spare.transAxes)
    fig.tight_layout()
    save(fig, out, "fig6_importance.png")


def fig7(top_all, out):
    """탑: 받은 피해 칸별, 딜을 많이/적게 넣은 탑의 실제 평균 골드 변화"""
    edges = [-np.inf, -3000, -1000, 1000, 3000, np.inf]
    labels = ["−3천\n미만", "−3천\n~−1천", "비슷", "1천\n~3천", "3천\n초과"]
    fig, axes = plt.subplots(1, 5, figsize=(17, 4.2), sharey=True)
    x = np.arange(5)
    for ax, w in zip(axes, WINDOWS):
        d = top_all[top_all.window == w].copy()
        d["bin"] = pd.cut(d.dmg_taken_diff, edges, labels=False)
        for name, mask, color in [("상대보다 딜을 많이 넣은 탑", d.dmg_dealt_diff > 0, "#257de0"),
                                  ("상대보다 딜을 적게 넣은 탑", d.dmg_dealt_diff <= 0, "#f47230")]:
            g = d[mask].groupby("bin").y.agg(["mean", "sem", "count"]).reindex(range(5))
            g.loc[g["count"] < 100, ["mean", "sem"]] = np.nan  # 표본이 적은 칸은 그리지 않음
            ax.fill_between(x, g["mean"] - 1.96 * g["sem"], g["mean"] + 1.96 * g["sem"], color=color, alpha=.15, lw=0)
            ax.plot(x, g["mean"], "-o", color=color, lw=2.2, ms=5, label=name)
        ax.axhline(0, color="#999999", lw=1)
        ax.set_xticks(x, labels, fontsize=9)
        ax.set_title(WIN_KO[w], color=TEXT, fontsize=12)
        ax.set_xlabel("받은 피해 차이 (본인 − 상대)", color=TEXT2, fontsize=9.5)
        style(ax)
    axes[0].set_ylabel("구간 동안 실제 골드 차이 변화 (평균)", color=TEXT)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=10.5, loc="upper right", ncol=2, bbox_to_anchor=(0.99, 1.07))
    fig.suptitle("그림 7. 탑의 받은 피해와 이후 성장 — 선이 오른쪽으로 내려가면 피해를 많이 받을수록 불리",
                 x=0.01, y=1.07, ha="left", color=TEXT, fontsize=14)
    fig.tight_layout()
    save(fig, out, "fig7_top_dependence.png")


def fig8(pred, out):
    """예측 골드 차이 변화 10분위별 실제 승률"""
    fig, axes = plt.subplots(1, 5, figsize=(17, 4.0), sharey=True)
    for ax, w in zip(axes, WINDOWS):
        ax.axhline(50, color="#bbbbbb", lw=1.2, ls="--")
        for pos in POSITIONS:
            d = pred[(pred.position == pos) & (pred.window == w)].copy()
            d["bin"] = pd.qcut(d.pred_ridge.rank(method="first"), 10, labels=False) + 1
            r = d.groupby("bin").win.mean() * 100
            ax.plot(r.index, r.values, "-o", color=POS_COLOR[pos], lw=1.6, ms=3.5, label=POS_KO[pos])
        ax.set_xticks([1, 5, 10])
        ax.set_ylim(20, 80)
        ax.set_title(WIN_KO[w], color=TEXT, fontsize=12)
        ax.set_xlabel("예측 칸 (1 = 불리, 10 = 유리)", color=TEXT2, fontsize=10)
        style(ax)
    axes[0].set_ylabel("실제 승률 (%)", color=TEXT)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=10.5, loc="upper right", ncol=5, bbox_to_anchor=(0.99, 1.06))
    fig.suptitle("그림 8. 예측한 성장과 실제 승률 (Ridge, 대표 조건)", x=0.01, y=1.06, ha="left", color=TEXT, fontsize=14)
    fig.tight_layout()
    save(fig, out, "fig8_winrate.png")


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
    test, top_all = {}, None
    for pos in POSITIONS:
        d = pd.read_csv(os.path.join(args.data, f"{pos}.csv"))
        if pos == "TOP":
            top_all = d
        test[pos] = d[d.matchId.isin(test_ids)]

    fig1(res, args.out)
    fig2(dlt, args.out)
    fig3(pred, args.out)
    coef_heatmaps(coef, args.out, None, "fig4_ridge_coef.png",
                  "그림 4. Ridge 가중치 (골드 포함, 대표 조건)")
    coef_heatmaps(coef, args.out, "F", "fig5_ridge_coef_nogold.png",
                  "그림 5. Ridge 가중치 (골드 제외, 조건 F)")
    fig6(models, test, args.out)
    fig7(top_all, args.out)
    fig8(pred, args.out)
    print(f"저장 위치: {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
