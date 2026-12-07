"""
5단계: TCI와 승패의 관계 (Readme 4장)

TCI  = Ridge 대표 조건이 예측한 구간 골드 차이 변화 (구간 시작 시점까지의 기록으로 본 '기대 성장')
기대 초과 = 실제 골드 차이 변화 − TCI (그 구간에서 기대보다 더 성장했는가)

평가 데이터(학습에 쓰지 않은 경기)만 사용한다. 한 경기의 두 팀 값은 부호만 반대이므로
블루팀(100) 기준으로 경기당 한 행을 만들고, 블루팀 승리를 맞히는지 본다.

실행: lol_project 폴더에서 (02_train_eval.py 실행 후)
    python 04_tci_win.py
결과: results/tci_win_auc.csv, results/tci_win_coef.csv
      figures/fig9_tci_winrate.png, fig10_tci_auc.png, fig11_tci_position.png
"""

import argparse
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

warnings.filterwarnings("ignore")

_available = {f.name for f in font_manager.fontManager.ttflist}
for name in ["Malgun Gothic", "AppleGothic", "Noto Sans CJK KR", "NanumGothic", "Noto Sans CJK JP"]:
    if name in _available:
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 11

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
POSITIONS = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"]
POS_KO = {"TOP": "탑", "JUNGLE": "정글", "MIDDLE": "미드", "BOTTOM": "원딜", "UTILITY": "서포터"}
WINDOWS = ["5-10", "10-14", "14-20", "20-25", "25-30"]
WIN_KO = {w: w.replace("-", "→") + "분" for w in WINDOWS}
WIN_COLOR = dict(zip(WINDOWS, ["#a9cdf5", "#6aa8ec", "#257de0", "#1a5fb0", "#0b3d78"]))
SEQ = LinearSegmentedColormap.from_list("seq", ["#f7f7f7", "#a9cdf5", "#257de0", "#0b3d78"])
SEED = 0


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


def team_table(pred, w):
    """블루팀 기준 경기당 한 행: 포지션별 TCI, 기대 초과, 시작 시점 골드 차이, 승패"""
    d = pred[(pred.window == w) & (pred.teamId == 100)].copy()
    d["tci"] = d.pred_ridge
    d["exc"] = d.y - d.pred_ridge
    t = d.pivot_table(index="matchId", columns="position", values=["tci", "exc", "y", "gold_diff"])
    win = d.groupby("matchId").win.first().loc[t.index].astype(int)
    return t, win


def cv_auc(X, y):
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    p = cross_val_predict(LogisticRegression(max_iter=1000), X, y, cv=cv, method="predict_proba")[:, 1]
    return roc_auc_score(y, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    pred = pd.read_csv(os.path.join(args.results, "pred_test.csv"))

    aucs, coefs, deciles = [], [], {}
    for w in WINDOWS:
        t, win = team_table(pred, w)
        g, tc, ex = t["gold_diff"][POSITIONS], t["tci"][POSITIONS], t["exc"][POSITIONS]
        aucs.append({
            "window": w, "matches": len(t),
            "팀 골드 차이 합 (구간 시작)": roc_auc_score(win, g.sum(axis=1)),
            "팀 TCI 합": roc_auc_score(win, tc.sum(axis=1)),
            "팀 기대 초과 합": roc_auc_score(win, ex.sum(axis=1)),
            "포지션별 TCI": cv_auc(tc.values / 100, win),
            "포지션별 TCI + 기대 초과": cv_auc(np.hstack([tc.values, ex.values]) / 100, win),
        })
        for kind, X in [("TCI", tc), ("기대 초과", ex)]:
            lr = LogisticRegression(max_iter=1000).fit(X / X.std(), win)
            for pos, c in zip(POSITIONS, lr.coef_[0]):
                coefs.append({"window": w, "kind": kind, "position": pos, "coef_per_sd": c})
        s = tc.sum(axis=1)
        b = pd.qcut(s.rank(method="first"), 10, labels=False) + 1
        deciles[w] = win.groupby(b).mean() * 100
        print(f"[{w}분] 경기 {len(t):,} | 팀 TCI 합 AUC {aucs[-1]['팀 TCI 합']:.3f}")

    auc_df = pd.DataFrame(aucs)
    coef_df = pd.DataFrame(coefs)
    auc_df.to_csv(os.path.join(args.results, "tci_win_auc.csv"), index=False)
    coef_df.to_csv(os.path.join(args.results, "tci_win_coef.csv"), index=False)

    # ---- 그림 9: 팀 TCI 합 10분위별 실제 승률 ----
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.axhline(50, color="#bbbbbb", lw=1.2, ls="--")
    for w in WINDOWS:
        r = deciles[w]
        ax.plot(r.index, r.values, "-o", color=WIN_COLOR[w], lw=2.2, ms=5, label=WIN_KO[w])
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("팀 TCI 합 칸 (1 = 기대 성장이 가장 낮음, 10 = 가장 높음)", color=TEXT)
    ax.set_ylabel("실제 승률 (%)", color=TEXT)
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=10, title="구간", title_fontsize=10, loc="upper left")
    ax.set_title("그림 9. 팀 TCI 합과 실제 승률 (평가 데이터)", loc="left", color=TEXT, fontsize=13)
    style(ax)
    save(fig, args.out, "fig9_tci_winrate.png")

    # ---- 그림 10: 구간별 승패 예측력 (AUC) ----
    fig, ax = plt.subplots(figsize=(8.5, 5))
    x = np.arange(len(WINDOWS))
    lines = [("팀 골드 차이 합 (구간 시작)", "#9c9c9c", "--"), ("팀 TCI 합", "#257de0", "-"),
             ("팀 기대 초과 합", "#f47230", "-"), ("포지션별 TCI + 기대 초과", "#0b3d78", "-")]
    for col, color, ls in lines:
        v = auc_df[col].values
        ax.plot(x, v, ls, marker="o", color=color, lw=2.2, ms=5, label=col)
        ax.text(x[-1] + .08, v[-1], f"{v[-1]:.2f}", va="center", fontsize=9.5, color=color)
    ax.axhline(.5, color="#bbbbbb", lw=1.2, ls=":")
    ax.set_xticks(x, [WIN_KO[w] for w in WINDOWS])
    ax.set_xlim(-.3, len(WINDOWS) - .5)
    ax.set_ylim(.45, 1)
    ax.set_ylabel("승패 예측 AUC (0.5 = 무작위, 1 = 완벽)", color=TEXT)
    ax.legend(frameon=False, fontsize=10, loc="upper left")
    ax.set_title("그림 10. 구간별 승패 예측력 (평가 데이터)", loc="left", color=TEXT, fontsize=13)
    style(ax)
    save(fig, args.out, "fig10_tci_auc.png")

    # ---- 그림 11: 포지션별 승패와의 연관 (로지스틱 회귀 계수) ----
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.6))
    vmax = coef_df.coef_per_sd.abs().max()
    for ax, kind in zip(axes, ["TCI", "기대 초과"]):
        t = coef_df[coef_df.kind == kind].pivot(index="position", columns="window", values="coef_per_sd")
        t = t.loc[POSITIONS, WINDOWS]
        ax.imshow(t.values, cmap=SEQ, vmin=0, vmax=vmax, aspect="auto")
        for i in range(t.shape[0]):
            for j in range(t.shape[1]):
                v = t.values[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=10.5,
                        color="white" if v > vmax * .55 else TEXT)
        ax.set_xticks(range(len(WINDOWS)), [WIN_KO[w] for w in WINDOWS], fontsize=9.5)
        ax.set_yticks(range(len(POSITIONS)), [POS_KO[p] for p in POSITIONS])
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xticks(np.arange(-.5, len(WINDOWS)), minor=True)
        ax.set_yticks(np.arange(-.5, len(POSITIONS)), minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="minor", length=0)
        ax.set_title(f"{kind}", loc="left", color=TEXT, fontsize=12)
    fig.suptitle("그림 11. 포지션별 TCI·기대 초과가 1 표준편차 클 때 승리 가능성의 변화 (로지스틱 회귀 계수)",
                 x=0.01, ha="left", color=TEXT, fontsize=13)
    fig.tight_layout()
    save(fig, args.out, "fig11_tci_position.png")
    print(auc_df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
