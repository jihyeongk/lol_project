"""
1단계: 학습용 데이터 만들기

match_*.json / timeline_*.json 원본을 한 번 읽어서
"선수 한 명 = 한 행"인 포지션별 CSV로 저장한다.

- 구간별 모델: 5→10, 10→14, 14→20, 20→25, 25→30분 (WINDOWS)
- 25·30분 구간은 그 시점까지 진행된 경기만 포함
- 피처: 구간 시작 시점(t0) 프레임 값 (Readme 2.2)
- 타겟: [t1분 골드 차이] - [t0분 골드 차이] (Readme 2.1)
- 한 선수가 구간마다 한 행씩, window 열로 구분
- 모든 차이 값은 "본인 - 같은 포지션 상대"

실행: lol_project 폴더에서
    python 01_build_dataset.py
결과: data/processed/TOP.csv, JUNGLE.csv, MIDDLE.csv, BOTTOM.csv, UTILITY.csv
      data/processed/build_log.txt (제외된 경기 수 등)
"""

import argparse
import csv
import glob
import json
import math
import os
import time
from collections import Counter
from datetime import datetime, timedelta, timezone

# ----------------------------------------------------------------------------
# 설정
# ----------------------------------------------------------------------------
# 구간별 모델: (피처 시점, 타겟 시점). 피처는 시작 시점 값, 타겟은 그 구간 동안의 골드 차이 변화
# 25분·30분 구간은 그 시점까지 진행된 경기만 들어간다 (긴 경기만 남는다는 점에 주의)
WINDOWS = [(5, 10), (10, 14), (14, 20), (20, 25), (25, 30)]
MIN_FRAMES = 21           # 모든 경기는 최소 20분 프레임까지 있어야 한다
MIN_DURATION_SEC = 1200   # 20분 이상 경기만
QUEUE_ID = 420            # 솔로랭크
KST = timezone(timedelta(hours=9))
START = datetime(2025, 1, 8, tzinfo=KST)
END = datetime(2025, 4, 8, tzinfo=KST)  # 4월 7일까지 포함

PROX_RADIUS = 1500        # 정글 적 라인 인접 반경
VALID_WARDS = {"SIGHT_WARD", "CONTROL_WARD", "YELLOW_TRINKET", "BLUE_TRINKET"}

POSITIONS = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"]
LANES = {"top": ["TOP"], "mid": ["MIDDLE"], "bot": ["BOTTOM", "UTILITY"]}

COMMON_COLS = ["gold_diff", "xp_diff", "cs_diff", "dmg_dealt_diff", "dmg_taken_diff"]
# 처치 관여(ka_diff): 킬 또는 어시스트로 관여한 모든 처치 (상대 정글러 포함 → 역갱·정글 교전도 반영). 정글·서포터 공통 정의
JUNGLE_COLS = ["prox_top_diff", "prox_mid_diff", "prox_bot_diff", "ka_diff"]
SUPPORT_COLS = ["ward_placed_diff", "ward_kill_diff", "ka_diff"]
META_COLS = ["window", "t_start", "t_end", "matchId", "teamId", "championName", "win", "gameCreation", "gameDuration"]

try:
    import orjson  # 있으면 JSON 읽기가 훨씬 빠르다 (pip install orjson)

    def load_json(path):
        with open(path, "rb") as f:
            return orjson.loads(f.read())
except ImportError:
    def load_json(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)


# ----------------------------------------------------------------------------
# 피처 계산
# ----------------------------------------------------------------------------
def frame_value(frame, pid, key):
    pf = frame["participantFrames"][str(pid)]
    if key == "cs":
        return pf["minionsKilled"] + pf["jungleMinionsKilled"]
    if key == "dmg_dealt":
        return pf["damageStats"]["totalDamageDoneToChampions"]
    if key == "dmg_taken":
        return pf["damageStats"]["totalDamageTaken"]
    return pf[key]  # totalGold, xp


def position_xy(frame, pid):
    p = frame["participantFrames"][str(pid)]["position"]
    return p["x"], p["y"]


def player_raw(frames, events, pid, enemy, position, t0, t1):
    """선수 한 명의 '본인 값'을 계산한다 (피처는 t0분, 타겟용 골드는 t1분). 차이는 나중에 상대 값과 빼서 만든다."""
    f14 = frames[t0]
    prox_frames = range(2, t0 + 1)  # 2분~t0분 (0~1분은 우물 출발이라 제외)
    raw = {
        "gold": frame_value(f14, pid, "totalGold"),
        "xp": frame_value(f14, pid, "xp"),
        "cs": frame_value(f14, pid, "cs"),
        "dmg_dealt": frame_value(f14, pid, "dmg_dealt"),
        "dmg_taken": frame_value(f14, pid, "dmg_taken"),
        "gold_target": frame_value(frames[t1], pid, "totalGold"),
    }

    if position == "JUNGLE":
        # 적 라인 인접률: 2~t0분 프레임 중 상대 라이너 반경 1,500 이내 비율
        for lane, roles in LANES.items():
            near = 0
            for k in prox_frames:
                me = position_xy(frames[k], pid)
                if any(math.dist(me, position_xy(frames[k], enemy[r])) < PROX_RADIUS for r in roles):
                    near += 1
            raw[f"prox_{lane}"] = near / len(prox_frames)
    if position in ("JUNGLE", "UTILITY"):
        # 처치 관여: t0분까지 킬 또는 어시스트로 관여한 모든 처치 수
        raw["ka"] = sum(1 for e in events if e["type"] == "CHAMPION_KILL"
                        and (e.get("killerId") == pid or pid in e.get("assistingParticipantIds", [])))

    if position == "UTILITY":
        raw["ward_placed"] = sum(1 for e in events if e["type"] == "WARD_PLACED"
                                 and e.get("creatorId") == pid and e.get("wardType") in VALID_WARDS)
        raw["ward_kill"] = sum(1 for e in events if e["type"] == "WARD_KILL"
                               and e.get("killerId") == pid and e.get("wardType") in VALID_WARDS)
    return raw


def make_row(me, opp, position):
    row = {
        "gold_diff": me["gold"] - opp["gold"],
        "xp_diff": me["xp"] - opp["xp"],
        "cs_diff": me["cs"] - opp["cs"],
        "dmg_dealt_diff": me["dmg_dealt"] - opp["dmg_dealt"],
        "dmg_taken_diff": me["dmg_taken"] - opp["dmg_taken"],
        # 타겟: [t1분 골드 차이] - [t0분 골드 차이]
        "y": (me["gold_target"] - opp["gold_target"]) - (me["gold"] - opp["gold"]),
    }
    if position == "JUNGLE":
        for c in JUNGLE_COLS:
            k = c.replace("_diff", "")
            row[c] = me[k] - opp[k]
    if position == "UTILITY":
        for c in SUPPORT_COLS:
            k = c.replace("_diff", "")
            row[c] = me[k] - opp[k]
    return row


# ----------------------------------------------------------------------------
# 경기 하나 처리
# ----------------------------------------------------------------------------
def process_match(match, timeline, stats, use_date_filter):
    info = match["info"]
    if info.get("queueId") != QUEUE_ID:
        stats["제외: 솔로랭크 아님"] += 1
        return None
    if use_date_filter:
        created = datetime.fromtimestamp(info["gameCreation"] / 1000, KST)
        if not (START <= created < END):
            stats["제외: 분석 기간 밖"] += 1
            return None
    if info["gameDuration"] < MIN_DURATION_SEC:
        stats["제외: 20분 미만"] += 1
        return None
    frames = timeline["info"]["frames"]
    if len(frames) < MIN_FRAMES:
        stats["제외: 프레임 부족"] += 1
        return None

    # 팀·포지션별 participantId 찾기
    slot = {}
    for p in info["participants"]:
        key = (p["teamId"], p["teamPosition"])
        if p["teamPosition"] not in POSITIONS or key in slot:
            stats["제외: 포지션 정보 이상"] += 1
            return None
        slot[key] = p
    if len(slot) != 10:
        stats["제외: 포지션 정보 이상"] += 1
        return None

    all_events = [e for f in frames for e in f["events"]]
    rows = {pos: [] for pos in POSITIONS}
    for t0, t1 in WINDOWS:
      if len(frames) <= t1:  # 이 구간 끝까지 진행되지 않은 경기는 이 구간에서만 뺀다
          stats[f"구간 {t0}-{t1}분 제외: 경기가 그 전에 끝남"] += 1
          continue
      stats[f"구간 {t0}-{t1}분 사용 경기"] += 1
      cutoff = frames[t0]["timestamp"]
      events = [e for e in all_events if e["timestamp"] <= cutoff]
      for pos in POSITIONS:
        raws = {}
        for team in (100, 200):
            enemy_team = 300 - team
            enemy = {r: slot[(enemy_team, r)]["participantId"] for r in POSITIONS}
            raws[team] = player_raw(frames, events, slot[(team, pos)]["participantId"], enemy, pos, t0, t1)
        for team in (100, 200):
            p = slot[(team, pos)]
            row = {
                "window": f"{t0}-{t1}", "t_start": t0, "t_end": t1,
                "matchId": match["metadata"]["matchId"],
                "teamId": team,
                "championName": p["championName"],
                "win": int(p["win"]),
                "gameCreation": info["gameCreation"],
                "gameDuration": info["gameDuration"],
            }
            row.update(make_row(raws[team], raws[300 - team], pos))
            rows[pos].append(row)
    return rows


# ----------------------------------------------------------------------------
# 메인
# ----------------------------------------------------------------------------
def find_pairs(root):
    pairs = []
    for mpath in glob.glob(os.path.join(root, "match_data", "match_*.json")) + \
                 glob.glob(os.path.join(root, "match_*.json")):
        d, name = os.path.split(mpath)
        tpath = os.path.join(d, name.replace("match_", "timeline_", 1))
        if os.path.exists(tpath):
            pairs.append((mpath, tpath))
    pairs.sort(key=lambda p: (os.path.dirname(p[0]), int(p[0].rsplit("_", 1)[1].split(".")[0])))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".", help="lol_project 폴더 경로")
    ap.add_argument("--out", default=os.path.join("data", "processed"))
    ap.add_argument("--limit", type=int, default=0, help="앞에서부터 N개 파일만 처리 (테스트용)")
    ap.add_argument("--no-date-filter", action="store_true", help="기간 필터 끄기 (테스트용)")
    args = ap.parse_args()

    pairs = find_pairs(args.root)
    if args.limit:
        pairs = pairs[:args.limit]
    print(f"파일 쌍 {len(pairs)}개를 처리합니다.")
    os.makedirs(args.out, exist_ok=True)

    cols = {
        pos: META_COLS + COMMON_COLS
        + (JUNGLE_COLS if pos == "JUNGLE" else [])
        + (SUPPORT_COLS if pos == "UTILITY" else [])
        + ["y"]
        for pos in POSITIONS
    }
    files = {pos: open(os.path.join(args.out, f"{pos}.csv"), "w", newline="", encoding="utf-8")
             for pos in POSITIONS}
    writers = {pos: csv.DictWriter(files[pos], fieldnames=cols[pos]) for pos in POSITIONS}
    for w in writers.values():
        w.writeheader()

    stats = Counter()
    seen = set()
    t0 = time.time()
    for k, (mpath, tpath) in enumerate(pairs, 1):
        try:
            matches = {m["metadata"]["matchId"]: m for m in load_json(mpath)}
            timelines = load_json(tpath)
        except Exception as e:  # 깨진 파일은 건너뛴다
            stats["제외: 파일 읽기 실패"] += 1
            print(f"  [경고] {mpath} 읽기 실패: {e}")
            continue

        for tl in timelines:
            mid = tl["metadata"]["matchId"]
            stats["전체 경기(중복 포함)"] += 1
            if mid in seen:
                stats["제외: 중복 경기"] += 1
                continue
            seen.add(mid)
            m = matches.get(mid)
            if m is None:
                stats["제외: 매치 데이터 없음"] += 1
                continue
            try:
                rows = process_match(m, tl, stats, not args.no_date_filter)
            except (KeyError, IndexError, TypeError) as e:
                stats["제외: 데이터 형식 오류"] += 1
                continue
            if rows is None:
                continue
            stats["사용한 경기"] += 1
            for pos in POSITIONS:
                writers[pos].writerows(rows[pos])

        if k % 20 == 0 or k == len(pairs):
            el = time.time() - t0
            print(f"  {k}/{len(pairs)} 파일 | 사용한 경기 {stats['사용한 경기']:,} | "
                  f"{el/60:.1f}분 경과, 남은 시간 약 {el/k*(len(pairs)-k)/60:.1f}분")

    for f in files.values():
        f.close()

    lines = [f"{k}: {v:,}" for k, v in sorted(stats.items())]
    with open(os.path.join(args.out, "build_log.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"저장 위치: {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
