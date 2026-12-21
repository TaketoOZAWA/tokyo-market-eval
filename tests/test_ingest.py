"""Unit tests for Tokyo market CSV normalization and causal panel building."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb
import pytest

from src.ingest.fetch_market import (
    build_normalized_tables,
    normalize_price_csv,
    normalize_quantity_csv,
)


def test_fresh_and_fish_normalization_and_causal_ffill(tmp_path: Path) -> None:
    fresh_price_csv = tmp_path / "fresh_price.csv"
    fresh_price_csv.write_text(
        "\ufeff分類,市場,青果市場ID,日付,種別,品名,販売方法,品種,産地,単位,高値(円),中値(円),安値(円)\n"
        "青果,豊洲,Sei_K1,2024-04-01,野菜,だいこん,相対,,千葉,10,1944,1620,1404\n"
        "青果,豊洲,Sei_K1,2024-04-01,野菜,だいこん,相対,,茨城,−,1000,800,600\n"
        "青果,豊洲,Sei_K1,2024-04-01,野菜,だいこん,相対,,埼玉,10,2000,,1600\n"
        "青果,豊洲,Sei_K1,2024-04-01,野菜,だいこん,第三者販売,,千葉,10,9999,9999,9999\n"
        "青果,豊洲,Sei_K1,2024-04-03,野菜,だいこん,相対,,千葉,10,2200,2000,1800\n",
        encoding="utf-8",
    )

    fresh_qty_csv = tmp_path / "fresh_qty.csv"
    fresh_qty_csv.write_text(
        "\ufeff分類,市場,青果市場ID,日付,種別,品名,販売方法,卸売数量(kg)\n"
        "青果,豊洲,Sei_K1,2024-04-01,野菜,だいこん,相対,1000\n"
        "青果,豊洲,Sei_K1,2024-04-01,野菜,だいこん,第三者販売,5000\n"
        "青果,豊洲,Sei_K1,2024-04-03,野菜,だいこん,相対,1200\n",
        encoding="utf-8",
    )

    fish_price_csv = tmp_path / "fish_price.csv"
    fish_price_csv.write_text(
        "\ufeff分類,市場,水産市場ID,日付,種別,品名,販売方法,産地,銘柄,高値(円),中値(円),安値(円)\n"
        "水産,豊洲,Sui_K1,2024-04-01,大物,まぐろ（冷凍）,せり・入札,各地海外込,,3000,2500,2000\n"
        "水産,豊洲,Sui_K1,2024-04-01,大物,まぐろ（冷凍）,商物分離,千葉,,9999,9999,9999\n"
        "水産,豊洲,Sui_K1,2024-04-03,大物,まぐろ（冷凍）,せり・入札,千葉,,3200,,2400\n",
        encoding="utf-8",
    )

    fish_qty_csv = tmp_path / "fish_qty.csv"
    fish_qty_csv.write_text(
        "\ufeff分類,市場,水産市場ID,日付,種別,品名,販売方法,卸売数量(kg)\n"
        "水産,豊洲,Sui_K1,2024-04-01,大物,まぐろ（冷凍）,せり・入札,500\n"
        "水産,豊洲,Sui_K1,2024-04-03,大物,まぐろ（冷凍）,せり・入札,600\n",
        encoding="utf-8",
    )

    conn = duckdb.connect(":memory:")
    try:
        assert normalize_price_csv(conn, fresh_price_csv, "fresh") == 5
        assert normalize_quantity_csv(conn, fresh_qty_csv, "fresh") == 3
        assert normalize_price_csv(conn, fish_price_csv, "fish") == 3
        assert normalize_quantity_csv(conn, fish_qty_csv, "fish") == 2

        # Check fresh unit division and '−' exclusion
        rows = conn.execute(
            """
            SELECT origin, unit_kg, mid_yen_per_kg, effective_mid_yen_per_kg
            FROM raw_prices
            WHERE category='fresh' AND date=DATE '2024-04-01' AND sales_method='相対'
            ORDER BY origin
            """
        ).fetchall()
        by_origin = {r[0]: r for r in rows}
        assert by_origin["千葉"][2] == pytest.approx(162.0)  # 1620 / 10
        assert by_origin["千葉"][3] == pytest.approx(162.0)
        assert by_origin["茨城"][1] is None  # '−' excluded
        assert by_origin["茨城"][3] is None
        assert by_origin["埼玉"][2] is None  # blank mid
        assert by_origin["埼玉"][3] == pytest.approx(180.0)  # (2000+1600)/2 / 10

        build_normalized_tables(conn)

        # Verify 第三者販売 / 商物分離 are excluded from market_daily_item
        daily = conn.execute(
            "SELECT category, item, date, mid_price, total_quantity_kg FROM market_daily_item ORDER BY category, date"
        ).fetchall()
        assert len(daily) == 4
        # ORDER BY category, date -> [fish 04-01, fish 04-03, fresh 04-01, fresh 04-03]
        assert daily[0][0] == "fish"
        assert daily[0][2] == date(2024, 4, 1)
        assert daily[0][3] == pytest.approx(2500.0)
        # fish 2024-04-03 blank mid -> (3200 + 2400)/2 = 2800
        assert daily[1][0] == "fish"
        assert daily[1][2] == date(2024, 4, 3)
        assert daily[1][3] == pytest.approx(2800.0)
        # fresh 2024-04-01 median of [162, 180] = 171, qty = 1000 (not 6000)
        assert daily[2][0] == "fresh"
        assert daily[2][2] == date(2024, 4, 1)
        assert daily[2][3] == pytest.approx(171.0)
        assert daily[2][4] == pytest.approx(1000.0)

        # Verify causal forward-fill on market-closed day 2024-04-02
        panel = conn.execute(
            """
            SELECT date, is_market_open, observed_mid_price, ffill_mid_price, days_since_last_trade
            FROM market_daily_panel
            WHERE item='だいこん'
            ORDER BY date
            """
        ).fetchall()
        assert len(panel) == 3
        assert panel[0] == (date(2024, 4, 1), True, pytest.approx(171.0), pytest.approx(171.0), 0)
        assert panel[1] == (date(2024, 4, 2), False, None, pytest.approx(171.0), 1)
        assert panel[2] == (date(2024, 4, 3), True, pytest.approx(200.0), pytest.approx(200.0), 0)
    finally:
        conn.close()
