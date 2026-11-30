import os
import sqlite3
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import requests
import streamlit as st
from scipy.stats import poisson
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, log_loss

# =====================================================================
# 1. КОНФИГУРАЦИЯ СТРАНИЦЫ И СТИЛИ
# =====================================================================
st.set_page_config(
    page_title="Охотник за прогнозами",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stButton > button {
        width: 100%;
        height: 3.3em;
        font-size: 16px;
        font-weight: 600;
        border-radius: 10px;
        border: 1px solid #2e3b4e;
        transition: all 0.2s ease-in-out;
    }
    .stButton > button:hover {
        border-color: #00c853;
        color: #00c853;
    }
    .metric-card {
        background-color: #161b22;
        padding: 14px 18px;
        border-radius: 10px;
        border: 1px solid #30363d;
        margin-bottom: 10px;
    }
    .high-prob {
        background-color: #14532d;
        color: #bbf7d0;
        padding: 3px 8px;
        border-radius: 6px;
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

API_BASE_URL = "https://v3.football.api-sports.io"
DB_PATH = "hunter_predictions.db"

POPULAR_LEAGUES = [
    {"id": 39, "name": "🏴󠁧󠁢󠁥󠁮󠁧󠁿 Англия • АПЛ", "country": "England"},
    {"id": 140, "name": "🇪🇸 Испания • Ла Лига", "country": "Spain"},
    {"id": 78, "name": "🇩🇪 Германия • Бундеслига", "country": "Germany"},
    {"id": 135, "name": "🇮🇹 Италия • Серия А", "country": "Italy"},
    {"id": 61, "name": "🇫🇷 Франция • Лига 1", "country": "France"},
    {"id": 94, "name": "🇵🇹 Португалия • Примейра", "country": "Portugal"},
    {"id": 88, "name": "🇳🇱 Нидерланды • Эредивизи", "country": "Netherlands"},
    {"id": 2, "name": "🏆 Лига чемпионов УЕФА", "country": "World"},
    {"id": 3, "name": "🌍 Лига Европы УЕФА", "country": "World"},
    {"id": 71, "name": "🇧🇷 Бразилия • Серия А", "country": "Brazil"},
    {"id": 253, "name": "🇺🇸 США • MLS", "country": "USA"},
]


# =====================================================================
# 2. ЛОКАЛЬНАЯ БАЗА ДАННЫХ (ЖУРНАЛ ПРОГНОЗОВ)
# =====================================================================
def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS predictions_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT,
            match_date TEXT,
            league_name TEXT,
            home_team TEXT,
            away_team TEXT,
            market TEXT,
            pick TEXT,
            probability REAL
        )
        """
    )
    conn.commit()
    conn.close()


def save_prediction_to_db(match_date, league_name, home_team, away_team, market, pick, probability):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO predictions_log (created_at, match_date, league_name, home_team, away_team, market, pick, probability)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
            match_date,
            league_name,
            home_team,
            away_team,
            market,
            pick,
            round(float(probability), 2),
        ),
    )
    conn.commit()
    conn.close()


def load_predictions_from_db() -> pd.DataFrame:
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM predictions_log ORDER BY id DESC LIMIT 300", conn)
    conn.close()
    return df


# =====================================================================
# 3. КЛИЕНТ API-FOOTBALL PRO С КЭШИРОВАНИЕМ
# =====================================================================
def get_api_key() -> str:
    if "api_key_input" in st.session_state and st.session_state["api_key_input"].strip():
        return st.session_state["api_key_input"].strip()
    try:
        if "API_FOOTBALL_KEY" in st.secrets:
            return str(st.secrets["API_FOOTBALL_KEY"]).strip()
    except Exception:
        pass
    return os.getenv("API_FOOTBALL_KEY", "").strip()


@st.cache_data(ttl=900, show_spinner=False)
def api_get(endpoint: str, params_tuple: tuple, api_key: str) -> dict:
    if not api_key:
        return {"errors": {"token": "API-ключ не задан"}, "response": []}
    headers = {"x-apisports-key": api_key}
    params = dict(params_tuple)
    try:
        resp = requests.get(f"{API_BASE_URL}/{endpoint}", headers=headers, params=params, timeout=20)
        resp.raise_for_status()
        return resp.json()
    except Exception as exc:
        return {"errors": {"network": str(exc)}, "response": []}


def check_api_status(api_key: str) -> dict:
    data = api_get("status", (), api_key)
    return data.get("response", {}) if isinstance(data.get("response"), dict) else {}


def get_current_season_year() -> int:
    now = datetime.utcnow()
    return now.year if now.month >= 7 else now.year - 1


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_all_leagues(api_key: str) -> list:
    data = api_get("leagues", (("current", "true"),), api_key)
    leagues = []
    for item in data.get("response", []):
        lg = item.get("league", {})
        cnt = item.get("country", {})
        seasons = item.get("seasons", [])
        cur_season = next((s["year"] for s in seasons if s.get("current")), get_current_season_year())
        if lg.get("id") and lg.get("name"):
            leagues.append(
                {
                    "id": int(lg["id"]),
                    "name": lg["name"],
                    "country": cnt.get("name", "Мир"),
                    "season": int(cur_season),
                    "label": f"{cnt.get('name', 'Мир')} — {lg['name']} (ID: {lg['id']})",
                }
            )
    return sorted(leagues, key=lambda x: (x["country"], x["name"]))


@st.cache_data(ttl=600, show_spinner=False)
def fetch_upcoming_fixtures(league_id: int, season: int, date_from: str, date_to: str, api_key: str) -> list:
    data = api_get(
        "fixtures",
        (
            ("league", league_id),
            ("season", season),
            ("from", date_from),
            ("to", date_to),
        ),
        api_key,
    )
    fixtures = []
    for item in data.get("response", []):
        fx = item.get("fixture", {})
        lg = item.get("league", {})
        teams = item.get("teams", {})
        status_short = fx.get("status", {}).get("short", "")
        if status_short in ("NS", "TBD", "1H", "HT", "2H"):
            fixtures.append(
                {
                    "fixture_id": int(fx["id"]),
                    "date": fx.get("date", "")[:16].replace("T", " "),
                    "league_id": int(lg.get("id", league_id)),
                    "league_name": lg.get("name", ""),
                    "country": lg.get("country", ""),
                    "home_id": int(teams["home"]["id"]),
                    "home_name": teams["home"]["name"],
                    "away_id": int(teams["away"]["id"]),
                    "away_name": teams["away"]["name"],
                }
            )
    return fixtures


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_season_completed_fixtures(league_id: int, season: int, api_key: str) -> list:
    data = api_get(
        "fixtures",
        (
            ("league", league_id),
            ("season", season),
            ("status", "FT"),
        ),
        api_key,
    )
    rows = []
    for item in data.get("response", []):
        fx = item.get("fixture", {})
        teams = item.get("teams", {})
        goals = item.get("goals", {})
        if goals.get("home") is None or goals.get("away") is None:
            continue
        hg = int(goals["home"])
        ag = int(goals["away"])
        outcome = 0 if hg > ag else (1 if hg == ag else 2)
        rows.append(
            {
                "fixture_id": int(fx["id"]),
                "date": fx.get("date", "")[:10],
                "home_id": int(teams["home"]["id"]),
                "home_name": teams["home"]["name"],
                "away_id": int(teams["away"]["id"]),
                "away_name": teams["away"]["name"],
                "home_goals": hg,
                "away_goals": ag,
                "outcome": outcome,
            }
        )
    return sorted(rows, key=lambda x: x["date"])


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_fixture_detailed_stats(fixture_id: int, api_key: str) -> dict:
    data = api_get("fixtures/statistics", (("fixture", fixture_id),), api_key)
    res = {}
    for team_block in data.get("response", []):
        tid = team_block.get("team", {}).get("id")
        if not tid:
            continue
        stats_map = {}
        for s in team_block.get("statistics", []):
            stype = s.get("type")
            val = s.get("value")
            if isinstance(val, str):
                val_clean = val.replace("%", "").strip()
                try:
                    val = float(val_clean)
                except ValueError:
                    val = None
            stats_map[stype] = val
        res[int(tid)] = stats_map
    return res


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_fixture_players(fixture_id: int, api_key: str) -> list:
    data = api_get("fixtures/players", (("fixture", fixture_id),), api_key)
    players_out = []
    for team_block in data.get("response", []):
        tname = team_block.get("team", {}).get("name", "")
        for p in team_block.get("players", []):
            pinfo = p.get("player", {})
            pstats = p.get("statistics", [{}])[0]
            games = pstats.get("games", {})
            shots = pstats.get("shots", {})
            goals = pstats.get("goals", {})
            cards = pstats.get("cards", {})
            minutes = games.get("minutes") or 0
            if minutes > 0:
                players_out.append(
                    {
                        "Команда": tname,
                        "Игрок": pinfo.get("name", "—"),
                        "Позиция": games.get("position", "—"),
                        "Минуты": int(minutes),
                        "Рейтинг": float(games["rating"]) if games.get("rating") else None,
                        "Удары (в створ)": f"{shots.get('total') or 0} ({shots.get('on') or 0})",
                        "Голы + Пас": f"{goals.get('total') or 0} + {goals.get('assists') or 0}",
                        "ЖК": int(cards.get("yellow") or 0),
                    }
                )
    return players_out


# =====================================================================
# 4. РАСЧЁТ ПРИЗНАКОВ, МОДЕЛЬ RANDOM FOREST И ПУАССОН
# =====================================================================
def compute_team_rolling_features(completed_matches: list, window: int = 6) -> dict:
    team_history = {}
    match_features = {}

    def get_recent(tid: int):
        hist = team_history.get(tid, [])
        if not hist:
            return None
        sub = hist[-window:]
        n = len(sub)
        pts = sum(x["pts"] for x in sub) / n
        gf = sum(x["gf"] for x in sub) / n
        ga = sum(x["ga"] for x in sub) / n
        win_rate = sum(1 for x in sub if x["pts"] == 3) / n
        btts_rate = sum(1 for x in sub if x["gf"] > 0 and x["ga"] > 0) / n
        over25_rate = sum(1 for x in sub if (x["gf"] + x["ga"]) > 2) / n
        return {
            "n": n,
            "pts": pts,
            "gf": gf,
            "ga": ga,
            "win_rate": win_rate,
            "btts_rate": btts_rate,
            "over25_rate": over25_rate,
            "recent_ids": [x["fixture_id"] for x in sub],
        }

    for m in completed_matches:
        hid, aid = m["home_id"], m["away_id"]
        h_feat = get_recent(hid)
        a_feat = get_recent(aid)
        if h_feat and a_feat and h_feat["n"] >= 3 and a_feat["n"] >= 3:
            match_features[m["fixture_id"]] = [
                h_feat["pts"],
                a_feat["pts"],
                h_feat["gf"],
                h_feat["ga"],
                a_feat["gf"],
                a_feat["ga"],
                h_feat["win_rate"],
                a_feat["win_rate"],
                h_feat["pts"] - a_feat["pts"],
                (h_feat["gf"] + a_feat["ga"]) / 2.0,
                (a_feat["gf"] + h_feat["ga"]) / 2.0,
            ]

        hg, ag = m["home_goals"], m["away_goals"]
        h_pts = 3 if hg > ag else (1 if hg == ag else 0)
        a_pts = 3 if ag > hg else (1 if ag == hg else 0)
        team_history.setdefault(hid, []).append(
            {"fixture_id": m["fixture_id"], "pts": h_pts, "gf": hg, "ga": ag}
        )
        team_history.setdefault(aid, []).append(
            {"fixture_id": m["fixture_id"], "pts": a_pts, "gf": ag, "ga": hg}
        )

    latest_profiles = {tid: get_recent(tid) for tid in team_history}
    return {"match_features": match_features, "latest_profiles": latest_profiles}


def train_league_rf_model(completed_matches: list, match_features: dict):
    X, y = [], []
    for m in completed_matches:
        fid = m["fixture_id"]
        if fid in match_features:
            X.append(match_features[fid])
            y.append(m["outcome"])

    if len(X) < 40:
        return None, {"samples": len(X), "accuracy": None, "log_loss": None}

    X_arr = np.array(X, dtype=float)
    y_arr = np.array(y, dtype=int)
    split_idx = int(len(X_arr) * 0.8)
    X_train, X_val = X_arr[:split_idx], X_arr[split_idx:]
    y_train, y_val = y_arr[:split_idx], y_arr[split_idx:]

    clf = RandomForestClassifier(
        n_estimators=250,
        max_depth=6,
        min_samples_leaf=5,
        random_state=42,
    )
    clf.fit(X_train, y_train)

    val_probs = clf.predict_proba(X_val)
    val_preds = clf.predict(X_val)
    acc = accuracy_score(y_val, val_preds) * 100.0
    ll = log_loss(y_val, val_probs, labels=[0, 1, 2])

    # Финальное обучение на всей доступной выборке лиги
    clf.fit(X_arr, y_arr)
    return clf, {"samples": len(X_arr), "accuracy": round(acc, 1), "log_loss": round(ll, 3)}


def collect_deep_team_metrics(recent_fixture_ids: list, team_id: int, api_key: str) -> dict:
    corners, yellows, xg_vals, shots_on = [], [], [], []
    for fid in recent_fixture_ids[-4:]:
        st_map = fetch_fixture_detailed_stats(fid, api_key)
        t_stats = st_map.get(team_id)
        if not t_stats:
            continue
        if t_stats.get("Corner Kicks") is not None:
            corners.append(float(t_stats["Corner Kicks"]))
        if t_stats.get("Yellow Cards") is not None:
            yellows.append(float(t_stats["Yellow Cards"]))
        if t_stats.get("expected_goals") is not None:
            xg_vals.append(float(t_stats["expected_goals"]))
        if t_stats.get("Shots on Goal") is not None:
            shots_on.append(float(t_stats["Shots on Goal"]))

    return {
        "corners_avg": round(float(np.mean(corners)), 2) if corners else None,
        "yellows_avg": round(float(np.mean(yellows)), 2) if yellows else None,
        "xg_avg": round(float(np.mean(xg_vals)), 2) if xg_vals else None,
        "shots_on_avg": round(float(np.mean(shots_on)), 2) if shots_on else None,
    }


def analyze_single_fixture(
    fixture: dict,
    profiles: dict,
    rf_model,
    api_key: str,
    include_deep_stats: bool = True,
) -> dict | None:
    hid, aid = fixture["home_id"], fixture["away_id"]
    hp = profiles.get(hid)
    ap = profiles.get(aid)
    if not hp or not ap or hp["n"] < 2 or ap["n"] < 2:
        return None

    # Ожидаемые голы (Пуассон) с учётом домашнего фактора
    lambda_home = max(0.25, ((hp["gf"] + ap["ga"]) / 2.0) * 1.10)
    lambda_away = max(0.20, ((ap["gf"] + hp["ga"]) / 2.0) * 0.92)

    max_g = 7
    prob_matrix = np.outer(
        [poisson.pmf(i, lambda_home) for i in range(max_g)],
        [poisson.pmf(j, lambda_away) for j in range(max_g)],
    )
    p_home_pois = float(np.tril(prob_matrix, -1).sum())
    p_draw_pois = float(np.trace(prob_matrix))
    p_away_pois = float(np.triu(prob_matrix, 1).sum())

    if rf_model is not None:
        vec = np.array(
            [
                [
                    hp["pts"],
                    ap["pts"],
                    hp["gf"],
                    hp["ga"],
                    ap["gf"],
                    ap["ga"],
                    hp["win_rate"],
                    ap["win_rate"],
                    hp["pts"] - ap["pts"],
                    (hp["gf"] + ap["ga"]) / 2.0,
                    (ap["gf"] + hp["ga"]) / 2.0,
                ]
            ],
            dtype=float,
        )
        rf_probs = rf_model.predict_proba(vec)[0]
        p1 = (0.55 * float(rf_probs[0]) + 0.45 * p_home_pois) * 100.0
        px = (0.55 * float(rf_probs[1]) + 0.45 * p_draw_pois) * 100.0
        p2 = (0.55 * float(rf_probs[2]) + 0.45 * p_away_pois) * 100.0
    else:
        p1 = p_home_pois * 100.0
        px = p_draw_pois * 100.0
        p2 = p_away_pois * 100.0

    # Нормализация 1X2
    total_1x2 = p1 + px + p2
    p1, px, p2 = (p1 / total_1x2) * 100.0, (px / total_1x2) * 100.0, (p2 / total_1x2) * 100.0

    # Тоталы и ОЗ на базе распределения Пуассона
    p_under_25 = sum(
        prob_matrix[i, j] for i in range(max_g) for j in range(max_g) if (i + j) <= 2
    ) * 100.0
    p_over_25 = max(0.0, 100.0 - p_under_25)

    p_under_15 = sum(
        prob_matrix[i, j] for i in range(max_g) for j in range(max_g) if (i + j) <= 1
    ) * 100.0
    p_over_15 = max(0.0, 100.0 - p_under_15)

    p_btts_yes = sum(
        prob_matrix[i, j] for i in range(1, max_g) for j in range(1, max_g)
    ) * 100.0

    # Углублённая статистика (угловые, ЖК, xG) только по реальным данным API
    corners_exp = None
    p_corners_over_85 = None
    yellows_exp = None
    p_yellows_over_35 = None
    xg_summary = "н/д"

    if include_deep_stats:
        h_deep = collect_deep_team_metrics(hp["recent_ids"], hid, api_key)
        a_deep = collect_deep_team_metrics(ap["recent_ids"], aid, api_key)
        if h_deep["corners_avg"] is not None and a_deep["corners_avg"] is not None:
            corners_exp = round(h_deep["corners_avg"] + a_deep["corners_avg"], 1)
            p_corners_over_85 = round((1.0 - poisson.cdf(8, corners_exp)) * 100.0, 1)
        if h_deep["yellows_avg"] is not None and a_deep["yellows_avg"] is not None:
            yellows_exp = round(h_deep["yellows_avg"] + a_deep["yellows_avg"], 1)
            p_yellows_over_35 = round((1.0 - poisson.cdf(3, yellows_exp)) * 100.0, 1)
        if h_deep["xg_avg"] is not None and a_deep["xg_avg"] is not None:
            xg_summary = f"{h_deep['xg_avg']} / {a_deep['xg_avg']}"

    # Определение лучшего исхода матча
    candidates = [
        ("П1", round(p1, 1)),
        ("Х", round(px, 1)),
        ("П2", round(p2, 1)),
        ("1Х", round(p1 + px, 1)),
        ("Х2", round(px + p2, 1)),
        ("ТБ 1.5", round(p_over_15, 1)),
        ("ТБ 2.5", round(p_over_25, 1)),
        ("ТМ 2.5", round(p_under_25, 1)),
        ("ОЗ — Да", round(p_btts_yes, 1)),
    ]
    if p_corners_over_85 is not None:
        candidates.append(("Угловые ТБ 8.5", p_corners_over_85))
    if p_yellows_over_35 is not None:
        candidates.append(("ЖК ТБ 3.5", p_yellows_over_35))

    best_pick, best_prob = max(candidates, key=lambda x: x[1])

    return {
        "fixture_id": fixture["fixture_id"],
        "Дата": fixture["date"],
        "Лига": fixture["league_name"],
        "Матч": f"{fixture['home_name']} — {fixture['away_name']}",
        "home_name": fixture["home_name"],
        "away_name": fixture["away_name"],
        "home_recent_ids": hp["recent_ids"],
        "away_recent_ids": ap["recent_ids"],
        "П1 %": round(p1, 1),
        "Х %": round(px, 1),
        "П2 %": round(p2, 1),
        "1Х %": round(p1 + px, 1),
        "Х2 %": round(px + p2, 1),
        "ТБ 1.5 %": round(p_over_15, 1),
        "ТБ 2.5 %": round(p_over_25, 1),
        "ОЗ Да %": round(p_btts_yes, 1),
        "Угловые (ожид.)": corners_exp if corners_exp is not None else "н/д",
        "Угл. ТБ 8.5 %": p_corners_over_85 if p_corners_over_85 is not None else np.nan,
        "ЖК (ожид.)": yellows_exp if yellows_exp is not None else "н/д",
        "ЖК ТБ 3.5 %": p_yellows_over_35 if p_yellows_over_35 is not None else np.nan,
        "xG (Хоз/Гост)": xg_summary,
        "Лучший исход": best_pick,
        "Макс. вер. %": best_prob,
    }
    # =====================================================================
# 5. ВИЗУАЛИЗАЦИЯ И ПОДСВЕТКА ВЕРОЯТНОСТЕЙ >= 70%
# =====================================================================
def highlight_high_probabilities(val):
    try:
        if isinstance(val, (int, float)) and not np.isnan(val) and float(val) >= 70.0:
            return "background-color: #14532d; color: #bbf7d0; font-weight: bold;"
    except Exception:
        pass
    return ""


def render_predictions_table(results: list, key_prefix: str):
    if not results:
        st.info("Нет матчей с достаточной историей команд для расчёта прогнозов за выбранный период.")
        return

    df_display = pd.DataFrame(results).sort_values(by="Макс. вер. %", ascending=False).reset_index(drop=True)

    prob_cols = [
        "П1 %",
        "Х %",
        "П2 %",
        "1Х %",
        "Х2 %",
        "ТБ 1.5 %",
        "ТБ 2.5 %",
        "ОЗ Да %",
        "Угл. ТБ 8.5 %",
        "ЖК ТБ 3.5 %",
        "Макс. вер. %",
    ]
    visible_cols = [
        "Дата",
        "Лига",
        "Матч",
        "Лучший исход",
        "Макс. вер. %",
        "П1 %",
        "Х %",
        "П2 %",
        "1Х %",
        "Х2 %",
        "ТБ 1.5 %",
        "ТБ 2.5 %",
        "ОЗ Да %",
        "Угловые (ожид.)",
        "Угл. ТБ 8.5 %",
        "ЖК (ожид.)",
        "ЖК ТБ 3.5 %",
        "xG (Хоз/Гост)",
    ]

    styled = (
        df_display[visible_cols]
        .style.map(highlight_high_probabilities, subset=prob_cols)
        .format(
            {col: "{:.1f}" for col in prob_cols},
            na_rep="н/д",
        )
    )
    st.dataframe(styled, use_container_width=True, hide_index=True)

    high_conf = [r for r in results if r["Макс. вер. %"] >= 70.0]
    if high_conf:
        st.success(f"Найдено уверенных прогнозов (вероятность ≥ 70%): **{len(high_conf)}**")
        if st.button("💾 Сохранить прогнозы ≥ 70% в журнал", key=f"save_high_{key_prefix}"):
            for item in high_conf:
                save_prediction_to_db(
                    item["Дата"],
                    item["Лига"],
                    item["home_name"],
                    item["away_name"],
                    "Автоотбор ≥ 70%",
                    item["Лучший исход"],
                    item["Макс. вер. %"],
                )
            st.toast("Прогнозы сохранены в базу данных!", icon="✅")


def run_league_pipeline(
    league_id: int,
    league_name: str,
    season: int,
    date_from: str,
    date_to: str,
    api_key: str,
    include_deep_stats: bool,
):
    with st.status(f"Анализ лиги «{league_name}»...", expanded=True) as status:
        st.write("1/4 Загрузка предстоящих матчей...")
        upcoming = fetch_upcoming_fixtures(league_id, season, date_from, date_to, api_key)
        if not upcoming:
            status.update(label="Предстоящих матчей за выбранный период не найдено", state="complete")
            st.warning(f"В лиге «{league_name}» с {date_from} по {date_to} нет запланированных матчей.")
            return

        st.write(f"2/4 Найдено матчей: {len(upcoming)}. Загрузка истории сезона {season}...")
        completed = fetch_season_completed_fixtures(league_id, season, api_key)
        if len(completed) < 15:
            prev_completed = fetch_season_completed_fixtures(league_id, season - 1, api_key)
            completed = prev_completed + completed

        st.write(f"3/4 Обучение модели Random Forest и расчёт формы ({len(completed)} сыгранных матчей)...")
        feat_bundle = compute_team_rolling_features(completed, window=6)
        rf_model, metrics = train_league_rf_model(completed, feat_bundle["match_features"])

        st.write("4/4 Расчёт вероятностей по рынкам (1X2, голы, ОЗ, угловые, ЖК, xG)...")
        results = []
        progress_bar = st.progress(0.0)
        for idx, fx in enumerate(upcoming):
            res = analyze_single_fixture(
                fx,
                feat_bundle["latest_profiles"],
                rf_model,
                api_key,
                include_deep_stats=include_deep_stats,
            )
            if res:
                results.append(res)
            progress_bar.progress((idx + 1) / len(upcoming))

        st.session_state["last_analysis_results"] = results
        st.session_state["last_analysis_meta"] = {
            "league_name": league_name,
            "metrics": metrics,
            "total_upcoming": len(upcoming),
        }
        status.update(label=f"Готово! Проанализировано матчей: {len(results)}", state="complete")


# =====================================================================
# 6. ГЛАВНЫЙ ИНТЕРФЕЙС ПРИЛОЖЕНИЯ
# =====================================================================
def main():
    init_db()

    st.title("⚽ Охотник за прогнозами")
    st.caption("Интеллектуальный анализ мирового футбола на базе реальной статистики API-Football Pro и машинного обучения")

    # Боковая панель настроек
    with st.sidebar:
        st.header("⚙️ Настройки и доступ")
        current_key = get_api_key()
        api_key_entered = st.text_input(
            "API-ключ API-Football",
            value=current_key,
            type="password",
            key="api_key_input",
            help="Подтягивается автоматически из Secrets или вводится вручную.",
        )

        if api_key_entered:
            if st.button("📡 Проверить тариф и лимит API"):
                info = check_api_status(api_key_entered)
                sub = info.get("subscription", {})
                req = info.get("requests", {})
                if sub:
                    st.success(
                        f"Тариф: **{sub.get('plan', '—')}** | "
                        f"Активен: **{'Да' if sub.get('active') else 'Нет'}**\n\n"
                        f"Запросов сегодня: **{req.get('current', 0)} / {req.get('limit_day', 0)}**"
                    )
                else:
                    st.error("Не удалось получить статус подписки. Проверьте ключ.")
        else:
            st.warning("Введите API-ключ API-Football или добавьте API_FOOTBALL_KEY в Secrets.")

        st.divider()
        st.subheader("📅 Параметры поиска")
        days_ahead = st.slider("Горизонт поиска матчей (дней)", min_value=1, max_value=14, value=4)
        include_deep = st.checkbox(
            "Глубокая статистика (угловые, ЖК, xG)",
            value=True,
            help="Загружает расширенную статистику последних матчей команд (расходует доп. запросы API).",
        )
        season_year = st.number_input(
            "Базовый год сезона",
            min_value=2022,
            max_value=2027,
            value=get_current_season_year(),
            step=1,
        )

    date_from = datetime.utcnow().strftime("%Y-%m-%d")
    date_to = (datetime.utcnow() + timedelta(days=int(days_ahead))).strftime("%Y-%m-%d")

    tab_leagues, tab_single, tab_journal = st.tabs(
        ["🏆 Лиги в одно нажатие", "🔍 Детальный разбор матча и игроков", "📒 Журнал прогнозов"]
    )

    # -----------------------------------------------------------------
    # ВКЛАДКА 1: КРУПНЫЕ КНОПКИ ПОПУЛЯРНЫХ ЛИГ + ПОИСК ПО МИРУ
    # -----------------------------------------------------------------
    with tab_leagues:
        st.subheader("Популярные турниры (анализ в одно нажатие)")
        st.write(f"Период поиска: **{date_from}** — **{date_to}**. Вероятности **≥ 70%** автоматически выделяются зелёным цветом.")

        cols_per_row = 3
        for i in range(0, len(POPULAR_LEAGUES), cols_per_row):
            row_cols = st.columns(cols_per_row)
            for j, col in enumerate(row_cols):
                if i + j < len(POPULAR_LEAGUES):
                    lg = POPULAR_LEAGUES[i + j]
                    with col:
                        if st.button(lg["name"], key=f"btn_lg_{lg['id']}"):
                            if not api_key_entered:
                                st.error("Сначала укажите API-ключ в боковом меню.")
                            else:
                                run_league_pipeline(
                                    league_id=lg["id"],
                                    league_name=lg["name"],
                                    season=int(season_year),
                                    date_from=date_from,
                                    date_to=date_to,
                                    api_key=api_key_entered,
                                    include_deep_stats=include_deep,
                                )

        st.divider()
        st.subheader("🌐 Все лиги мира (поиск по любой стране)")
        if api_key_entered:
            all_leagues = fetch_all_leagues(api_key_entered)
            if all_leagues:
                league_labels = [item["label"] for item in all_leagues]
                selected_label = st.selectbox(
                    "Выберите любую лигу мира из списка:",
                    options=league_labels,
                    index=0,
                    key="world_league_select",
                )
                selected_league_obj = next(x for x in all_leagues if x["label"] == selected_label)
                if st.button("🚀 Запустить анализ выбранной мировой лиги", key="btn_world_league"):
                    run_league_pipeline(
                        league_id=selected_league_obj["id"],
                        league_name=selected_league_obj["label"],
                        season=selected_league_obj["season"],
                        date_from=date_from,
                        date_to=date_to,
                        api_key=api_key_entered,
                        include_deep_stats=include_deep,
                    )
        else:
            st.info("Укажите API-ключ, чтобы загрузить полный каталог футбольных лиг мира.")

        # Отображение результатов последнего массового анализа
        if "last_analysis_results" in st.session_state:
            st.divider()
            meta = st.session_state.get("last_analysis_meta", {})
            metrics = meta.get("metrics", {})
            st.subheader(f"📊 Результаты анализа: {meta.get('league_name', '')}")

            m1, m2, m3 = st.columns(3)
            m1.metric("Обучающая выборка (матчей)", metrics.get("samples", 0))
            m2.metric(
                "Точность модели на проверке",
                f"{metrics['accuracy']}%" if metrics.get("accuracy") is not None else "Мало данных",
            )
            m3.metric(
                "Log Loss модели",
                str(metrics["log_loss"]) if metrics.get("log_loss") is not None else "н/д",
            )

            render_predictions_table(st.session_state["last_analysis_results"], key_prefix="main_results")

    # -----------------------------------------------------------------
    # ВКЛАДКА 2: САМОСТОЯТЕЛЬНЫЙ ВЫБОР МАТЧА И СТАТИСТИКА ИГРОКОВ
    # -----------------------------------------------------------------
    with tab_single:
        st.subheader("Детальный разбор выбранного матча и форма игроков")
        results_list = st.session_state.get("last_analysis_results", [])

        if not results_list:
            st.info("Сначала выберите любую лигу на первой вкладке, чтобы загрузить список предстоящих матчей.")
        else:
            # Передаём в selectbox исключительно строковые названия (без DataFrame!)
            match_titles = [f"{r['Дата']} | {r['Матч']}" for r in results_list]
            chosen_title = st.selectbox("Выберите матч для глубокого анализа:", options=match_titles, key="single_match_box")
            chosen_idx = match_titles.index(chosen_title)
            match_data = results_list[chosen_idx]

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Победа хозяев (П1)", f"{match_data['П1 %']}%")
            c2.metric("Ничья (Х)", f"{match_data['Х %']}%")
            c3.metric("Победа гостей (П2)", f"{match_data['П2 %']}%")
            c4.metric("Лучший исход", f"{match_data['Лучший исход']} ({match_data['Макс. вер. %']}%)")

            st.markdown("### Вероятности по всем рынкам")
            markets_summary = [
                {"Рынок": "Победа хозяев (П1)", "Вероятность %": match_data["П1 %"]},
                {"Рынок": "Ничья (Х)", "Вероятность %": match_data["Х %"]},
                {"Рынок": "Победа гостей (П2)", "Вероятность %": match_data["П2 %"]},
                {"Рынок": "1Х (хозяева не проиграют)", "Вероятность %": match_data["1Х %"]},
                {"Рынок": "Х2 (гости не проиграют)", "Вероятность %": match_data["Х2 %"]},
                {"Рынок": "Тотал больше 1.5 голов", "Вероятность %": match_data["ТБ 1.5 %"]},
                {"Рынок": "Тотал больше 2.5 голов", "Вероятность %": match_data["ТБ 2.5 %"]},
                {"Рынок": "Обе забьют — Да", "Вероятность %": match_data["ОЗ Да %"]},
            ]
            if not pd.isna(match_data["Угл. ТБ 8.5 %"]):
                markets_summary.append(
                    {"Рынок": f"Угловые ТБ 8.5 (ожид. {match_data['Угловые (ожид.)']})", "Вероятность %": match_data["Угл. ТБ 8.5 %"]}
                )
            if not pd.isna(match_data["ЖК ТБ 3.5 %"]):
                markets_summary.append(
                    {"Рынок": f"Жёлтые карточки ТБ 3.5 (ожид. {match_data['ЖК (ожид.)']})", "Вероятность %": match_data["ЖК ТБ 3.5 %"]}
                )

            df_m = pd.DataFrame(markets_summary)
            st.dataframe(
                df_m.style.map(highlight_high_probabilities, subset=["Вероятность %"]).format({"Вероятность %": "{:.1f}%"}),
                use_container_width=True,
                hide_index=True,
            )

            st.markdown("### Индивидуальная статистика игроков (по последним сыгранным матчам команд)")
            if api_key_entered and st.button("👟 Загрузить статистику игроков обеих команд", key="load_players_btn"):
                players_rows = []
                last_home_fx = match_data["home_recent_ids"][-1] if match_data["home_recent_ids"] else None
                last_away_fx = match_data["away_recent_ids"][-1] if match_data["away_recent_ids"] else None

                if last_home_fx:
                    for p in fetch_fixture_players(last_home_fx, api_key_entered):
                        if p["Команда"] == match_data["home_name"]:
                            players_rows.append(p)
                if last_away_fx:
                    for p in fetch_fixture_players(last_away_fx, api_key_entered):
                        if p["Команда"] == match_data["away_name"]:
                            players_rows.append(p)

                if players_rows:
                    df_players = pd.DataFrame(players_rows).sort_values(
                        by=["Команда", "Рейтинг"], ascending=[True, False], na_position="last"
                    )
                    st.dataframe(df_players, use_container_width=True, hide_index=True)
                else:
                    st.warning("API-Football не предоставил поимённую статистику игроков для последних матчей этих команд.")

    # -----------------------------------------------------------------
    # ВКЛАДКА 3: ЖУРНАЛ СОХРАНЁННЫХ ПРОГНОЗОВ
    # -----------------------------------------------------------------
    with tab_journal:
        st.subheader("📒 Журнал сохранённых прогнозов")
        df_log = load_predictions_from_db()
        if df_log.empty:
            st.info("Журнал пока пуст. Сохраняйте перспективные прогнозы с первой вкладки.")
        else:
            df_log_renamed = df_log.rename(
                columns={
                    "created_at": "Сохранено (UTC)",
                    "match_date": "Дата матча",
                    "league_name": "Лига",
                    "home_team": "Хозяева",
                    "away_team": "Гости",
                    "market": "Режим",
                    "pick": "Прогноз",
                    "probability": "Вероятность %",
                }
            )
            st.dataframe(
                df_log_renamed.drop(columns=["id"]).style.map(
                    highlight_high_probabilities, subset=["Вероятность %"]
                ),
                use_container_width=True,
                hide_index=True,
            )


if __name__ == "__main__":
    main()
