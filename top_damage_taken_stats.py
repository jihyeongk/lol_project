# 탑(TOP) 포지션의 시점별 누적 받은 피해량(damageStats.totalDamageTaken) 통계
# 사용법: lol_project 폴더에 두고 실행 -> python top_damage_taken_stats.py
# 결과: 화면 출력 + top_damage_taken_stats.csv 저장

import csv
import glob
import json
import os
import statistics as st
from datetime import datetime, timezone

DATA_DIR = "match_data"
MIN_DURATION_SEC = 1200          # 20분 이상 경기만
START = datetime(2025, 1, 8, tzinfo=timezone.utc)
END = datetime(2025, 4, 8, tzinfo=timezone.utc)  # 4월 7일까지 포함
MINUTES = [5, 10, 15, 20, 25, 30]


def main():
    values = {mi: [] for mi in MINUTES}
    final, per_min = [], []
    n_games = 0
    seen = set()

    match_files = sorted(glob.glob(os.path.join(DATA_DIR, "match_*.json")),
                         key=lambda p: int(p.split("_")[-1].split(".")[0]))
    for k, mpath in enumerate(match_files, 1):
        tpath = os.path.join(os.path.dirname(mpath),
                             os.path.basename(mpath).replace("match_", "timeline_"))
        if not os.path.exists(tpath):
            continue
        with open(mpath, encoding="utf-8") as f:
            matches = {m["metadata"]["matchId"]: m for m in json.load(f)}
        with open(tpath, encoding="utf-8") as f:
            timelines = json.load(f)

        for tl in timelines:
            mid = tl["metadata"]["matchId"]
            m = matches.get(mid)
            if m is None or mid in seen:
                continue
            info = m["info"]
            created = datetime.fromtimestamp(info["gameCreation"] / 1000, timezone.utc)
            if info["gameDuration"] < MIN_DURATION_SEC or not (START <= created < END):
                continue
            seen.add(mid)
            n_games += 1
            frames = tl["info"]["frames"]
            for p in info["participants"]:
                if p["teamPosition"] != "TOP":
                    continue
                pid = str(p["participantId"])
                for mi in MINUTES:
                    if mi < len(frames):
                        values[mi].append(frames[mi]["participantFrames"][pid]["damageStats"]["totalDamageTaken"])
                final.append(p["totalDamageTaken"])
                per_min.append(p["totalDamageTaken"] / (info["gameDuration"] / 60))

        if k % 50 == 0:
            print(f"{k}/{len(match_files)} 파일 처리, 누적 경기 {n_games}")

    rows = []
    print(f"\n대상 경기 수: {n_games}")
    if not final:
        print("조건에 맞는 경기가 없습니다. DATA_DIR 경로와 기간 설정을 확인하세요.")
        return
    print(f"{'시점':>6} {'선수수':>7} {'평균':>9} {'중앙값':>9} {'표준편차':>9}")
    for mi in MINUTES:
        v = values[mi]
        if len(v) < 2:
            continue
        r = [f"{mi}분", len(v), round(st.mean(v)), round(st.median(v)), round(st.stdev(v))]
        rows.append(r)
        print(f"{r[0]:>6} {r[1]:>7} {r[2]:>9,} {r[3]:>9,} {r[4]:>9,}")
    r = ["종료", len(final), round(st.mean(final)), round(st.median(final)), round(st.stdev(final))]
    rows.append(r)
    print(f"{r[0]:>6} {r[1]:>7} {r[2]:>9,} {r[3]:>9,} {r[4]:>9,}")
    print(f"분당 받은 피해 평균: {st.mean(per_min):,.0f}")

    with open("top_damage_taken_stats.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["시점", "선수수", "평균", "중앙값", "표준편차"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
