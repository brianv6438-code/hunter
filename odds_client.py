from typing import Any
import requests
import streamlit as st

ODDS_URL = "https://v3.football.api-sports.io/odds"


@st.cache_data(ttl=300, show_spinner=False)
def fetch_fixture_odds_raw(api_key: str, fixture_id: int) -> dict[str, Any]:
    """Запрашивает сырые коэффициенты для конкретного матча по fixture_id."""
    if not api_key or not fixture_id:
        return {"fixture_id": fixture_id, "bookmakers": []}

    headers = {"x-apisports-key": api_key}
    params = {"fixture": int(fixture_id)}

    try:
        response = requests.get(ODDS_URL, headers=headers, params=params, timeout=15)
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError) as exc:
        return {"fixture_id": fixture_id, "bookmakers": [], "error": str(exc)}

    items = payload.get("response") or []
    if not items or not isinstance(items, list):
        return {"fixture_id": fixture_id, "bookmakers": []}

    first_item = items[0] if isinstance(items[0], dict) else {}
    resp_fixture_id = (first_item.get("fixture") or {}).get("id")

    # Защита от несоответствия ID матча
    if resp_fixture_id is not None and int(resp_fixture_id) != int(fixture_id):
        return {
            "fixture_id": fixture_id,
            "bookmakers": [],
            "error": f"Несовпадение fixture_id: ожидался {fixture_id}, получен {resp_fixture_id}",
        }

    bookmakers = first_item.get("bookmakers") or []
    return {"fixture_id": int(fixture_id), "bookmakers": bookmakers}


def extract_market_odds(
    bookmakers: list[dict[str, Any]],
    market_keywords: tuple[str, ...] = ("corner", "corners"),
) -> list[dict[str, Any]]:
    """Извлекает котировки по нужным рынкам (например, угловым) с привязкой к букмекеру."""
    rows: list[dict[str, Any]] = []
    if not isinstance(bookmakers, list):
        return rows

    for bm in bookmakers:
        if not isinstance(bm, dict):
            continue
        bookmaker_name = str(bm.get("name") or "Неизвестный букмекер")
        bets = bm.get("bets") or []
        if not isinstance(bets, list):
            continue

        for bet in bets:
            if not isinstance(bet, dict):
                continue
            bet_name = str(bet.get("name") or "")
            if not any(kw in bet_name.lower() for kw in market_keywords):
                continue

            values = bet.get("values") or []
            if not isinstance(values, list):
                continue

            for val in values:
                if not isinstance(val, dict):
                    continue
                rows.append(
                    {
                        "Букмекер": bookmaker_name,
                        "Рынок": bet_name,
                        "Исход": str(val.get("value") or ""),
                        "Коэффициент": val.get("odd"),
                    }
                )

    return rows
