"""
2~3단계: 데이터 점검 + 학습·평가

data/processed/{POSITION}.csv 를 읽어
포지션 x 구간(5→10 ... 25→30분) x 조건마다 기준선 / Ridge / LightGBM 을 학습하고 평가한다.

실행: lol_project 폴더에서
    python 02_train_eval.py
결과: results/results.csv          조건별 성능 (RMSE, MAE, R2, 95% 신뢰구간)
      results/delta_vs_C.csv       기본 조건 C 대비 성능 변화와 95% 신뢰구간
      results/ridge_coef.csv       Ridge 가중치 (표준화 기준)
      results/data_check.csv       데이터 점검 요약
      results/pred_test.csv        평가 데이터 예측값 (그림용)
      results/models.pkl           학습한 모델 (그림용)
"""

import argparse
import os
import pickle
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")  # LightGBM의 반복 경고 숨기기

SEED = 42
POSITIONS = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"]
WINDOWS = ["5-10", "10-14", "14-20", "20-25", "25-30"]  # 01_build_dataset.py의 구간
JG = ["prox_top_diff", "prox_mid_diff", "prox_bot_diff", "ka_diff"]
SUP = ["ward_placed_diff", "ward_kill_diff", "ka_diff"]


def conditions(pos):
    """Readme 2.2 조건표. 포지션 전용 조건은 해당 포지션에서만 쓴다."""
    c = {
        "A": ["gold_diff"],
        "B": ["xp_diff"],
        "C": ["gold_diff", "xp_diff"],
        "D": ["gold_diff", "xp_diff", "dmg_dealt_diff"],
    }
    f = ["xp_diff", "cs_diff", "dmg_dealt_diff"]
    if pos == "TOP":
        c["E"] = ["gold_diff", "xp_diff", "dmg_taken_diff", "dmg_dealt_diff"]
        f = f + ["dmg_taken_diff"]
    if pos == "JUNGLE":
        c["G"] = ["gold_diff", "xp_diff"] + JG
        f = f + JG
    if pos == "UTILITY":
        f = f + SUP
    c["F"] = f
    if pos == "UTILITY":
        c["H"] = SUP
        c["I"] = SUP + ["gold_diff", "dmg_dealt_diff"]
    return c


# 포지션별로 "가장 많은 피처를 쓰는 대표 조건" (그림 3~7에서 사용)
MAIN = {"TOP": "E", "JUNGLE": "G", "MIDDLE": "D", "BOTTOM": "D", "UTILITY": "I"}


def split_matches(match_ids):
    """경기 ID 기준 60/20/20 분할. 같은 경기의 두 선수는 항상 같은 쪽."""
    ids = np.array(sorted(set(match_ids)))
    rng = np.random.default_rng(SEED)
    rng.shuffle(ids)
    n = len(ids)
    return set(ids[: int(n * .6)]), set(ids[int(n * .6): int(n * .8)]), set(ids[int(n * .8):])


def r2(y, p):
    # 같은 경기 두 선수가 부호만 반대라 y 평균이 0 이므로, 기준선(항상 0)과 비교하는 R2
    return 1 - np.sum((y - p) ** 2) / np.sum(y ** 2)


def fit_ridge(Xtr, ytr, Xva, yva):
    # with_mean=False: 평균을 빼지 않고 크기만 맞춘다 → "본인-상대" 부호 대칭 유지
    sc = StandardScaler(with_mean=False).fit(Xtr)
    best = None
    for a in [0.01, 0.1, 1, 10, 100, 1000, 10000]:
        m = Ridge(alpha=a, fit_intercept=False).fit(sc.transform(Xtr), ytr)
        s = r2(yva, m.predict(sc.transform(Xva)))
        if best is None or s > best[0]:
            best = (s, a, m)
    return {"scaler": sc, "model": best[2], "alpha": best[1]}


def pred_ridge(obj, X):
    return obj["model"].predict(obj["scaler"].transform(X))


def fit_lgbm(Xtr, ytr, Xva, yva):
    best = None
    for leaves in [7, 15, 31]:
        for min_child in [50, 200]:
            m = lgb.LGBMRegressor(
                n_estimators=3000, learning_rate=0.03, num_leaves=leaves,
                min_child_samples=min_child, subsample=0.8, subsample_freq=1,
                colsample_bytree=1.0, random_state=SEED, verbose=-1)
            m.fit(Xtr, ytr, eval_set=[(Xva, yva)],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
            s = r2(yva, pred_lgbm(m, Xva))
            if best is None or s > best[0]:
                best = (s, m)
    return best[1]


def pred_lgbm(m, X):
    # "상대 입장에서 보면 결과도 반대"가 되도록 대칭화: (f(x) - f(-x)) / 2
    return (m.predict(X) - m.predict(-X)) / 2


def bootstrap_r2(test, preds, n_boot=1000):
    """평가 경기를 경기 단위로 다시 뽑아 R2 분포를 만든다. preds: {name: 예측값 배열}"""
    g = test.groupby("matchId").indices
    keys = list(g.keys())
    idx = [g[k] for k in keys]
    y = test["y"].to_numpy()
    sst_m = np.array([np.sum(y[i] ** 2) for i in idx])
    sse_m = {k: np.array([np.sum((y[i] - p[i]) ** 2) for i in idx]) for k, p in preds.items()}
    rng = np.random.default_rng(SEED)
    w = rng.multinomial(len(keys), np.ones(len(keys)) / len(keys), size=n_boot)  # (B, 경기 수)
    sst_b = w @ sst_m
    return {k: 1 - (w @ v) / sst_b for k, v in sse_m.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join("data", "processed"))
    ap.add_argument("--out", default="results")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    results, deltas, coefs, checks, pred_rows, models = [], [], [], [], [], {}
    split = None

    for pos in POSITIONS:
      full = pd.read_csv(os.path.join(args.data, f"{pos}.csv"))
      if split is None:
          split = split_matches(full["matchId"])  # 경기 단위 분할은 모든 구간·포지션에 공통
      for win in WINDOWS:
        df = full[full.window == win]
        tr = df[df.matchId.isin(split[0])].reset_index(drop=True)
        va = df[df.matchId.isin(split[1])].reset_index(drop=True)
        te = df[df.matchId.isin(split[2])].reset_index(drop=True)

        # ---- 데이터 점검 ----
        y = df["y"]
        checks.append({
            "position": pos, "window": win, "rows": len(df), "matches": df.matchId.nunique(),
            "missing": int(df.isna().sum().sum()), "y_mean": y.mean(), "y_sd": y.std(),
            "y_p01": y.quantile(.01), "y_p99": y.quantile(.99),
            "train_rows": len(tr), "val_rows": len(va), "test_rows": len(te)})
        print(f"\n[{pos} {win}분] 학습 {len(tr):,} / 검증 {len(va):,} / 평가 {len(te):,}행, "
              f"타겟 표준편차 {y.std():,.0f}", flush=True)

        preds = {"baseline": np.zeros(len(te))}
        for cname, cols in conditions(pos).items():
            Xtr, Xva, Xte = (d[cols].to_numpy(float) for d in (tr, va, te))
            ytr, yva = tr["y"].to_numpy(float), va["y"].to_numpy(float)

            rid = fit_ridge(Xtr, ytr, Xva, yva)
            gbm = fit_lgbm(Xtr, ytr, Xva, yva)
            preds[f"Ridge|{cname}"] = pred_ridge(rid, Xte)
            preds[f"LightGBM|{cname}"] = pred_lgbm(gbm, Xte)
            models[(pos, win, cname)] = {"cols": cols, "ridge": rid, "lgbm": gbm}

            for c, w in zip(cols, rid["model"].coef_):
                coefs.append({"position": pos, "window": win, "condition": cname, "feature": c,
                              "coef_per_sd": w, "alpha": rid["alpha"]})
            print(f"  조건 {cname}: Ridge R2 {r2(te.y.to_numpy(), preds[f'Ridge|{cname}']):.3f}"
                  f" | LightGBM R2 {r2(te.y.to_numpy(), preds[f'LightGBM|{cname}']):.3f}", flush=True)

        # ---- 평가 지표 + 부트스트랩 ----
        yte = te["y"].to_numpy(float)
        boot = bootstrap_r2(te, preds, args.n_boot)
        for key, p in preds.items():
            model, cname = (key.split("|") + ["-"])[:2]
            lo, hi = np.percentile(boot[key], [2.5, 97.5])
            results.append({
                "position": pos, "window": win, "condition": cname, "model": model,
                "n_features": 0 if model == "baseline" else len(conditions(pos)[cname]),
                "RMSE": np.sqrt(np.mean((yte - p) ** 2)), "MAE": np.mean(np.abs(yte - p)),
                "R2": r2(yte, p), "R2_lo": lo, "R2_hi": hi})
        for model in ["Ridge", "LightGBM"]:
            base = f"{model}|C"
            for cname in conditions(pos):
                if cname == "C":
                    continue
                d = boot[f"{model}|{cname}"] - boot[base]
                deltas.append({
                    "position": pos, "window": win, "model": model, "condition": cname,
                    "dR2": r2(yte, preds[f"{model}|{cname}"]) - r2(yte, preds[base]),
                    "dR2_lo": np.percentile(d, 2.5), "dR2_hi": np.percentile(d, 97.5)})

        main_c = MAIN[pos]
        pr = te[["matchId", "teamId", "win", "y"]].copy()
        pr["position"] = pos
        pr["window"] = win
        pr["condition"] = main_c
        pr["pred_ridge"] = preds[f"Ridge|{main_c}"]
        pr["pred_lgbm"] = preds[f"LightGBM|{main_c}"]
        for c in conditions(pos)[main_c]:
            pr[c] = te[c]
        pred_rows.append(pr)

    pd.DataFrame(checks).to_csv(os.path.join(args.out, "data_check.csv"), index=False)
    pd.DataFrame(results).to_csv(os.path.join(args.out, "results.csv"), index=False)
    pd.DataFrame(deltas).to_csv(os.path.join(args.out, "delta_vs_C.csv"), index=False)
    pd.DataFrame(coefs).to_csv(os.path.join(args.out, "ridge_coef.csv"), index=False)
    pd.concat(pred_rows).to_csv(os.path.join(args.out, "pred_test.csv"), index=False)
    with open(os.path.join(args.out, "models.pkl"), "wb") as f:
        pickle.dump(models, f)
    print(f"\n저장 위치: {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
