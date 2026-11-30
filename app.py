import streamlit as st
import pandas as pd
import numpy as np
import sqlite3
import os
import math
import json
import pickle
import hashlib
from pathlib import Path
from datetime import date, timedelta, datetime, timezone
import requests

ROOT = Path(__file__).parent
DB = ROOT / "hunter.db"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)
CACHE_DIR = ROOT / "api_cache"
CACHE_DIR.mkdir(exist_ok=True)
BASE = "https://v3.football.api-sports.io"

st.set_page_config(page_title="ОХОТНИК ЗА ПРОГНОЗАМИ", page_icon="🐺", layout="wide")

st.markdown(
    """
<style>
.stApp {background:radial-gradient(circle at 85% 0%,#19304a 0%,#0b1220 48%,#080d17 100%);}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#13233a,#0b1220);border-right:1px solid #2b405d;}
.block-container{padding-top:2rem;max-width:1500px;}
h1,h2,h3{letter-spacing:-.025em;}
div.stButton>button,div.stDownloadButton>button{min-height:3.2rem;padding:.6rem 1.2rem;border-radius:12px;font-weight:750;border:1px solid #3b82f6;}
div.stButton>button[kind="primary"]{background:linear-gradient(100deg,#16a34a,#0d9488);border:0;color:white;}
div.stButton>button:hover,div.stDownloadButton>button:hover{transform:translateY(-1px);border-color:#22c55e;}
div[data-testid="stMetric"]{background:linear-gradient(145deg,#14243a,#101a2b);border:1px solid #293b55;padding:1rem;border-radius:16px;}
div[data-testid="stAlert"]{border-radius:14px;}
div[data-testid="stDataFrame"]{border:1px solid #293b55;border-radius:12px;overflow:hidden;}
</style>
""",
    unsafe_allow_html=True,
)


def db():
    conn = sqlite3.connect(DB, timeout=30)
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def init_db():
    with db() as c:
        c.execute(
            """CREATE TABLE IF NOT EXISTS predictions(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT,
                fixture_id INTEGER,
                match_name TEXT,
                market TEXT,
                selection TEXT,
                probability REAL,
                odds REAL,
                edge REAL,
                ev REAL,
                result TEXT DEFAULT 'Ожидает'
            )"""
        )
        c.execute(
            """CREATE TABLE IF NOT EXISTS api_log(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT,
                endpoint TEXT,
                status TEXT,
                requests_left TEXT
            )"""
        )
        c.execute(
            """CREATE TABLE IF NOT EXISTS model_runs(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT,
                league INTEGER,
                season INTEGER,
                samples INTEGER,
                accuracy REAL,
                logloss REAL,
                model_file TEXT
            )"""
        )


init_db()


def get_key():
    p = ROOT / ".env"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.startswith("API_FOOTBALL_KEY="):
                return line.split("=", 1)[1].strip()
    try:
        if "API_FOOTBALL_KEY" in st.secrets:
            return str(st.secrets["API_FOOTBALL_KEY"]).strip()
    except Exception:
        pass
    return os.getenv("API_FOOTBALL_KEY", "")


def api(endpoint, params=None, key=None):
    if not key:
        return None, "Нет API-ключа. Добавь его в разделе «Настройки и API»."
    params = params or {}
    key_id = hashlib.sha256(key.strip().encode("utf-8")).hexdigest()[:12]
    identity = endpoint + "|" + json.dumps(params, sort_keys=True, ensure_ascii=False) + "|" + key_id
    cache_path = CACHE_DIR / (hashlib.sha256(identity.encode("utf-8")).hexdigest() + ".json")

    if endpoint == "/status":
        ttl = 60
    elif endpoint in ("/leagues", "/teams/seasons"):
        ttl = 86400
    elif endpoint == "/fixtures" and "ids" in params:
        ttl = 86400
    elif endpoint == "/fixtures" and "league" in params:
        ttl = 900
    elif endpoint == "/fixtures":
        ttl = 300
    else:
        ttl = 3600

    try:
        if cache_path.exists():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            age = (datetime.now(timezone.utc) - datetime.fromisoformat(cached["saved_at"])).total_seconds()
            if age <= ttl:
                cached["data"]["cached"] = True
                if "left" in cached["data"]:
                    st.session_state["remaining"] = cached["data"]["left"]
                return cached["data"], None

        r = requests.get(
            BASE + endpoint,
            headers={"x-apisports-key": key.strip()},
            params=params,
            timeout=35,
        )
        if r.status_code == 401:
            return None, "401 — ключ неверный или не активирован."
        if r.status_code == 403:
            return None, "403 — тариф не разрешает этот запрос."
        if r.status_code == 429:
            return None, "429 — дневной лимит запросов исчерпан."
        r.raise_for_status()

        j = r.json()
        if j.get("errors"):
            return None, f"API {endpoint} ответил ошибкой: {j['errors']}"

        left = r.headers.get("x-ratelimit-requests-remaining", "н/д")
        st.session_state["remaining"] = left

        data = {
            "items": j.get("response", []),
            "left": left,
            "limit": r.headers.get("x-ratelimit-requests-limit", "н/д"),
            "results": j.get("results", 0),
            "paging": j.get("paging", {}),
            "cached": False,
        }
        cache_path.write_text(
            json.dumps({"saved_at": datetime.now(timezone.utc).isoformat(), "data": data}, ensure_ascii=False),
            encoding="utf-8",
        )
        with db() as c:
            c.execute(
                "INSERT INTO api_log(created_at,endpoint,status,requests_left) VALUES(?,?,?,?)",
                (datetime.now(timezone.utc).isoformat(), endpoint, "OK", str(data["left"])),
            )
        return data, None
    except requests.RequestException as e:
        return None, f"Сетевая ошибка: {e}"
    except (ValueError, KeyError):
        return None, "API вернул некорректный ответ."


def account_status(key):
    data, err = api("/status", {}, key)
    if err:
        return None, err
    payload = data["items"] if isinstance(data["items"], dict) else {}
    return payload, None


def poisson_probs(lh, la, maxg=10):
    def pm(l):
        vals = [math.exp(-l)]
        for k in range(1, maxg + 1):
            vals.append(vals[-1] * l / k)
        return vals

    ph, pa = pm(lh), pm(la)
    p = {
        "Победа хозяев": 0.0,
        "Ничья": 0.0,
        "Победа гостей": 0.0,
        "ТБ 1.5": 0.0,
        "ТБ 2.5": 0.0,
        "ТБ 3.5": 0.0,
        "Обе забьют — да": 0.0,
        "Обе забьют — нет": 0.0,
    }
    for h, x in enumerate(ph):
        for a, y in enumerate(pa):
            q = x * y
            if h > a:
                p["Победа хозяев"] += q
            elif h == a:
                p["Ничья"] += q
            else:
                p["Победа гостей"] += q
            if h + a >= 2:
                p["ТБ 1.5"] += q
            if h + a >= 3:
                p["ТБ 2.5"] += q
            if h + a >= 4:
                p["ТБ 3.5"] += q
            if h > 0 and a > 0:
                p["Обе забьют — да"] += q

    p["Обе забьют — нет"] = 1.0 - p["Обе забьют — да"]
    p["ТМ 1.5"] = 1.0 - p["ТБ 1.5"]
    p["ТМ 2.5"] = 1.0 - p["ТБ 2.5"]
    p["ТМ 3.5"] = 1.0 - p["ТБ 3.5"]
    return p


def _numeric_stat(stat_list, stat_name):
    for item in stat_list or []:
        if str(item.get("type", "")).strip().lower() == stat_name.lower():
            value = item.get("value")
            if value is None:
                return None
            try:
                if isinstance(value, str):
                    value = value.replace("%", "").strip()
                return float(value)
            except (TypeError, ValueError):
                return None
    return None


def summary_form(df):
    if df is None or df.empty:
        return None
    home = df[df.is_home == True]
    away = df[df.is_home == False]
    return {
        "games": len(df),
        "gf": float(df.gf.mean()),
        "ga": float(df.ga.mean()),
        "points": float(df.points.mean()),
        "winrate": float((df.points == 3).mean()),
        "home_gf": float(home.gf.mean()) if len(home) else float(df.gf.mean()),
        "home_ga": float(home.ga.mean()) if len(home) else float(df.ga.mean()),
        "away_gf": float(away.gf.mean()) if len(away) else float(df.gf.mean()),
        "away_ga": float(away.ga.mean()) if len(away) else float(df.ga.mean()),
        "home_n": len(home),
        "away_n": len(away),
    }


FEATURES = [
    "h_gf",
    "h_ga",
    "h_pts",
    "h_win",
    "a_gf",
    "a_ga",
    "a_pts",
    "a_win",
    "h_home_gf",
    "h_home_ga",
    "a_away_gf",
    "a_away_ga",
    "goal_diff_form",
]


def feature_row(h, a):
    return [
        h["gf"],
        h["ga"],
        h["points"],
        h["winrate"],
        a["gf"],
        a["ga"],
        a["points"],
        a["winrate"],
        h["home_gf"],
        h["home_ga"],
        a["away_gf"],
        a["away_ga"],
        (h["gf"] - h["ga"]) - (a["gf"] - a["ga"]),
    ]


def make_training(fixtures, min_prior=3):
    histories = {}
    X, y, yh, ya = [], [], [], []
    games = sorted(fixtures, key=lambda z: z.get("fixture", {}).get("date", ""))
    groups = {}
    for item in games:
        day = item.get("fixture", {}).get("date", "")[:10]
        groups.setdefault(day, []).append(item)

    for _, day_games in groups.items():
        additions = []
        for item in day_games:
            f = item.get("fixture", {})
            t = item.get("teams", {})
            g = item.get("goals", {})
            if f.get("status", {}).get("short") not in ("FT", "AET", "PEN"):
                continue
            hs, aw = t.get("home", {}), t.get("away", {})
            hid, aid = hs.get("id"), aw.get("id")
            gh, ga = g.get("home"), g.get("away")
            if not hid or not aid or gh is None or ga is None:
                continue
            hh = histories.get(hid, [])
            ah = histories.get(aid, [])
            if len(hh) >= min_prior and len(ah) >= min_prior:
                X.append(feature_row(summary_form(pd.DataFrame(hh)), summary_form(pd.DataFrame(ah))))
                y.append(0 if gh > ga else 1 if gh == ga else 2)
                yh.append(gh)
                ya.append(ga)
            additions.append((hid, aid, gh, ga))

        for hid, aid, gh, ga in additions:
            for team_id, is_home, gf, against in ((hid, True, gh, ga), (aid, False, ga, gh)):
                histories.setdefault(team_id, []).append(
                    {
                        "is_home": is_home,
                        "gf": gf,
                        "ga": against,
                        "points": 3 if gf > against else 1 if gf == against else 0,
                    }
                )

    return (
        np.asarray(X, dtype=float),
        np.asarray(y, dtype=int),
        np.asarray(yh, dtype=float),
        np.asarray(ya, dtype=float),
    )


def train_league(league, season, years_count, key):
    league_data, league_err = api("/leagues", {"id": int(league)}, key)
    if league_err:
        return None, f"Не удалось проверить сезоны лиги {league}: {league_err}"
    rows = league_data["items"]
    if not rows:
        return None, f"API не нашёл лигу с ID {league}."

    available = []
    for row in rows:
        for item in row.get("seasons", []):
            val = item.get("year") if isinstance(item, dict) else item
            if str(val).isdigit():
                available.append(int(val))

    candidates = sorted(set(v for v in available if v <= int(season)), reverse=True)
    if not candidates:
        candidates = list(range(int(season), int(season) - 8, -1))

    all_fixtures, loaded, errors = [], [], []
    for yr in candidates[: min(len(candidates), int(years_count) + 4)]:
        data, err = api("/fixtures", {"league": int(league), "season": int(yr)}, key)
        if err:
            errors.append(f"{yr}: {err}")
            continue
        loaded.append(yr)
        all_fixtures.extend(data["items"])
        if len(loaded) >= int(years_count):
            break

    unique = {}
    for item in all_fixtures:
        fid = item.get("fixture", {}).get("id")
        if fid is not None:
            unique[str(fid)] = item

    if not unique:
        return None, "Не удалось получить доступные исторические сезоны. " + " | ".join(errors[-4:])

    X, y, yh, ya = make_training(list(unique.values()))
    if len(y) < 60:
        return None, (
            f"После объединения сезонов {loaded} получено {len(y)} пригодных примеров; нужно минимум 60. "
            "Увеличь глубину истории или выбери более крупную лигу. "
            + ("Ошибки API: " + " | ".join(errors[-3:]) if errors else "")
        )

    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss

    split = max(1, int(len(y) * 0.8))
    if len(y) - split < 10:
        split = len(y) - 10

    clf = RandomForestClassifier(
        n_estimators=450,
        max_depth=8,
        min_samples_leaf=4,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X[:split], y[:split])
    pred = clf.predict(X[split:])
    proba = clf.predict_proba(X[split:])

    aligned = np.zeros((len(pred), 3))
    for i, c in enumerate(clf.classes_):
        aligned[:, int(c)] = proba[:, i]

    ytest = y[split:]
    acc = float(accuracy_score(ytest, pred))
    bal = float(balanced_accuracy_score(ytest, pred))
    macro = float(f1_score(ytest, pred, average="macro", zero_division=0))
    ll = float(log_loss(ytest, aligned, labels=[0, 1, 2]))

    majority = int(np.bincount(y[:split], minlength=3).argmax())
    baseline_acc = float(np.mean(ytest == majority))
    freq = np.bincount(y[:split], minlength=3).astype(float) + 1.0
    baseline_probs = freq / freq.sum()
    baseline_ll = float(log_loss(ytest, np.tile(baseline_probs, (len(ytest), 1)), labels=[0, 1, 2]))
    brier = float(np.mean(np.sum((aligned - np.eye(3)[ytest]) ** 2, axis=1)))

    rh = RandomForestRegressor(n_estimators=350, max_depth=8, min_samples_leaf=4, random_state=43, n_jobs=-1)
    ra = RandomForestRegressor(n_estimators=350, max_depth=8, min_samples_leaf=4, random_state=44, n_jobs=-1)
    rh.fit(X[:split], yh[:split])
    ra.fit(X[:split], ya[:split])

    newest = max(loaded)
    path = MODEL_DIR / f"league_{league}_{newest}_{len(loaded)}y.pkl"
    pack = {
        "clf": clf,
        "rh": rh,
        "ra": ra,
        "features": FEATURES,
        "league": int(league),
        "season": newest,
        "season_to": newest,
        "seasons_used": loaded,
        "samples": len(y),
        "accuracy": acc,
        "balanced_accuracy": bal,
        "macro_f1": macro,
        "logloss": ll,
        "majority_accuracy": baseline_acc,
        "majority_logloss": baseline_ll,
        "brier": brier,
        "test_size": len(ytest),
        "train_size": split,
    }
    with open(path, "wb") as f:
        pickle.dump(pack, f)

    with db() as c:
        c.execute(
            "INSERT INTO model_runs(created_at,league,season,samples,accuracy,logloss,model_file) VALUES(?,?,?,?,?,?,?)",
            (datetime.now(timezone.utc).isoformat(), league, newest, len(y), acc, ll, path.name),
        )

    return {
        "path": path,
        "samples": len(y),
        "accuracy": acc,
        "balanced_accuracy": bal,
        "macro_f1": macro,
        "logloss": ll,
        "majority_accuracy": baseline_acc,
        "majority_logloss": baseline_ll,
        "brier": brier,
        "test_size": len(ytest),
        "seasons": loaded,
        "skipped": errors,
        "feature_importance": sorted(zip(FEATURES, clf.feature_importances_), key=lambda z: z[1], reverse=True),
    }, None


def load_model(league, season):
    candidates = []
    for path in MODEL_DIR.glob(f"league_{int(league)}_*.pkl"):
        try:
            with open(path, "rb") as f:
                obj = pickle.load(f)
            saved = int(obj.get("season_to", obj.get("season", 0)))
            if saved <= int(season):
                candidates.append((saved, obj))
        except Exception:
            continue
    return sorted(candidates, key=lambda x: x[0], reverse=True)[0][1] if candidates else None


def _league_season(league_id, key):
    data, err = api("/leagues", {"id": int(league_id)}, key)
    if err:
        return None, err
    if not data["items"]:
        return None, "API не вернул сведения о лиге."

    row = data["items"][0]
    seasons = row.get("seasons", [])
    today = date.today()

    selected = next((x for x in seasons if isinstance(x, dict) and x.get("current")), None)
    if selected is None:
        active = []
        for x in seasons:
            try:
                if date.fromisoformat(x.get("start", "1900-01-01")) <= today <= date.fromisoformat(x.get("end", "1900-01-01")):
                    active.append(x)
            except Exception:
                pass
        if active:
            selected = active[-1]

    if selected is None:
        valid = [x for x in seasons if isinstance(x, dict) and str(x.get("year", "")).isdigit() and int(x["year"]) <= today.year]
        if not valid:
            return None, "Не удалось определить действующий сезон."
        selected = max(valid, key=lambda x: int(x["year"]))

    return {
        "season": int(selected["year"]),
        "coverage": selected.get("coverage", {}),
        "name": row.get("league", {}).get("name", row.get("name", "")),
    }, None


def _fixture_date(item):
    raw = item.get("fixture", {}).get("date", "")
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00")).date()
    except Exception:
        return None


def _fixture_state(item):
    return item.get("fixture", {}).get("status", {}).get("short", "")


MAIN_LEAGUES = [
    {"id": 39, "name": "Англия · Премьер-лига", "flag": "🏴"},
    {"id": 140, "name": "Испания · Ла Лига", "flag": "🇪🇸"},
    {"id": 78, "name": "Германия · Бундеслига", "flag": "🇩🇪"},
    {"id": 135, "name": "Италия · Серия А", "flag": "🇮🇹"},
    {"id": 61, "name": "Франция · Лига 1", "flag": "🇫🇷"},
    {"id": 94, "name": "Португалия · Примейра", "flag": "🇵🇹"},
    {"id": 88, "name": "Нидерланды · Эредивизи", "flag": "🇳🇱"},
    {"id": 2, "name": "Лига чемпионов УЕФА", "flag": "🏆"},
    {"id": 3, "name": "Лига Европы УЕФА", "flag": "🌍"},
    {"id": 71, "name": "Бразилия · Серия А", "flag": "🇧🇷"},
    {"id": 253, "name": "США · МЛС", "flag": "🇺🇸"},
]


def team_history_from_season(fixtures, team_id, before_date, n=10):
    rows = []
    for item in fixtures:
        day = _fixture_date(item)
        if day is None or day >= before_date or _fixture_state(item) not in ("FT", "AET", "PEN"):
            continue
        teams = item.get("teams", {})
        goals = item.get("goals", {})
        home, away = teams.get("home", {}), teams.get("away", {})
        gh, ga = goals.get("home"), goals.get("away")
        if gh is None or ga is None:
            continue
        if int(home.get("id", -1)) == int(team_id):
            gf, against, is_home, opponent = gh, ga, True, away.get("name")
        elif int(away.get("id", -1)) == int(team_id):
            gf, against, is_home, opponent = ga, gh, False, home.get("name")
        else:
            continue
        rows.append(
            {
                "date": day.isoformat(),
                "is_home": is_home,
                "gf": gf,
                "ga": against,
                "points": 3 if gf > against else 1 if gf == against else 0,
                "opponent": opponent,
                "fixture_id": item.get("fixture", {}).get("id"),
            }
        )
    if not rows:
        return pd.DataFrame(columns=["date", "is_home", "gf", "ga", "points", "opponent", "fixture_id"])
    return pd.DataFrame(rows).sort_values("date").tail(int(n)).reset_index(drop=True)


def _detail_batches(fixture_ids, key, max_batches=8):
    ids = sorted({int(x) for x in fixture_ids if x})
    details, errors, calls = {}, [], 0
    for i in range(0, min(len(ids), max_batches * 20), 20):
        chunk = ids[i : i + 20]
        data, err = api("/fixtures", {"ids": "-".join(map(str, chunk))}, key)
        calls += 1
        if err:
            errors.append(err)
            break
        for item in data["items"]:
            fid = item.get("fixture", {}).get("id")
            if fid is not None:
                details[int(fid)] = item
    return details, errors, calls, len(ids)


def _embedded_team_stats(detail, team_id):
    for block in detail.get("statistics") or []:
        if int(block.get("team", {}).get("id", -1)) == int(team_id):
            stats = block.get("statistics", [])
            return {
                "corners": _numeric_stat(stats, "Corner Kicks"),
                "yellow": _numeric_stat(stats, "Yellow Cards"),
                "red": _numeric_stat(stats, "Red Cards"),
                "xg": _numeric_stat(stats, "Expected Goals"),
            }
    return {}


def advanced_team_form(history, team_id, details):
    rows = []
    for _, match in history.tail(5).iterrows():
        detail = details.get(int(match["
