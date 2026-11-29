"""CLI-facing date/time and range parsing."""

from typing import cast

import pandas as pd
import pytest

from sombras.shadow import (
    month_uses_explicit_years,
    parse_hour_range,
    parse_month_range,
    solar_times,
    solar_times_fixed_hour,
)

TZ = "Europe/Madrid"


class TestParseHourRange:
    def test_single_hour(self):
        assert parse_hour_range("15") == [(15, 0)]

    def test_hour_with_minutes(self):
        assert parse_hour_range("13:30") == [(13, 30)]

    def test_ascending_range(self):
        assert parse_hour_range("13-17") == [(h, 0) for h in range(13, 18)]

    def test_range_with_minutes(self):
        assert parse_hour_range("13:30-17:30") == [(h, 30) for h in range(13, 18)]

    @pytest.mark.parametrize("bad", ["25", "12:60", "abc", "", "1.5", "-3"])
    def test_invalid_clock(self, bad):
        with pytest.raises(SystemExit, match="Invalid"):
            parse_hour_range(bad)

    def test_descending_range_rejected(self):
        with pytest.raises(SystemExit, match="ascending"):
            parse_hour_range("17-13")

    def test_mixed_minutes_rejected(self):
        with pytest.raises(SystemExit, match="share"):
            parse_hour_range("13:30-17:00")


class TestParseMonthRange:
    def test_single_month_of_year(self):
        assert parse_month_range("6", year=2025) == [(2025, 6)]

    def test_single_month_defaults_to_current_year(self):
        assert parse_month_range("6") == [(pd.Timestamp.today().year, 6)]

    def test_same_year_range(self):
        assert parse_month_range("6-8", year=2025) == [
            (2025, 6), (2025, 7), (2025, 8)]

    def test_explicit_single_month(self):
        assert parse_month_range("2025-06") == [(2025, 6)]

    def test_explicit_range_spanning_years(self):
        assert parse_month_range("2026-10:2027-03") == [
            (2026, 10), (2026, 11), (2026, 12),
            (2027, 1), (2027, 2), (2027, 3)]

    @pytest.mark.parametrize("bad", [
        "13", "0", "2025-13", "2025-6", "8-6", "2026-02:2025-01",
        "2025-6-8", "foo",
    ])
    def test_invalid(self, bad):
        with pytest.raises(SystemExit, match="Invalid|ascending|chronological"):
            parse_month_range(bad, year=2025)

    def test_descending_same_year_range_suggests_explicit_form(self):
        with pytest.raises(SystemExit, match="YYYY-MM:YYYY-MM"):
            parse_month_range("8-6", year=2025)


class TestMonthUsesExplicitYears:
    @pytest.mark.parametrize("month,expected", [
        ("6", False), ("6-8", False),
        ("2025-06", True), ("2026-10:2027-03", True),
    ])
    def test_cases(self, month, expected):
        assert month_uses_explicit_years(month) is expected


class TestSolarTimes:
    def test_whole_day_hourly(self):
        t = solar_times(date="2025-06-21", step_min=60)
        assert len(t) == 24
        assert str(t.tz) == TZ
        t0 = cast(pd.Timestamp, t[0])
        assert t0.strftime("%Y-%m-%d %H:%M") == "2025-06-21 00:00"

    def test_whole_year(self):
        t = solar_times(year=2025, step_min=60)
        assert len(t) == 8760
        t1 = cast(pd.Timestamp, t[-1])
        assert t1.strftime("%Y-%m-%d %H:%M") == "2025-12-31 23:00"

    def test_date_with_hour_range(self):
        hours = parse_hour_range("9-17")
        t = solar_times(date="2025-06-21", step_min=60, hours=hours)
        assert len(t) == 9
        assert cast(pd.Timestamp, t[0]).hour == 9
        assert cast(pd.Timestamp, t[-1]).hour == 17


class TestSolarTimesFixedHour:
    def test_single_month(self):
        t = solar_times_fixed_hour(year=2025, months=[(2025, 2)], hour="12:00")
        assert len(t) == 28
        assert (t.hour == 12).all()
        assert str(t.tz) == TZ

    def test_whole_year(self):
        t = solar_times_fixed_hour(year=2025, hour="12")
        assert len(t) == 365

    def test_months_spanning_years_are_sorted(self):
        months = [(2026, 1), (2025, 11), (2025, 12)]
        t = solar_times_fixed_hour(months=months, hour="12:00")
        assert len(t) == 30 + 31 + 31
        assert t.is_monotonic_increasing
        t0 = cast(pd.Timestamp, t[0])
        assert t0.strftime("%Y-%m-%d %H:%M") == "2025-11-01 12:00"

    def test_nonexistent_dst_time_shifts_forward(self):
        # 2025-03-30 02:30 does not exist in Europe/Madrid (clocks jump to 03:00)
        t = solar_times_fixed_hour(months=[(2025, 3)], hour="02:30")
        assert len(t) == 31
        assert any(t.date == pd.Timestamp("2025-03-30").date())

    def test_ambiguous_dst_time_resolves(self):
        # 2025-10-26 02:30 occurs twice in Europe/Madrid
        t = solar_times_fixed_hour(months=[(2025, 10)], hour="02:30")
        assert len(t) == 31

    def test_hour_range_expands(self):
        t = solar_times_fixed_hour(months=[(2025, 2)], hour="9-11")
        assert len(t) == 84
        assert set(t.hour) == {9, 10, 11}
