from datetime import date
from pathlib import Path

import pytest

from hawkes_cbb import data


def test_season_path_respects_env(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	monkeypatch.setenv("HAWKES_CBB_DATA", str(tmp_path))
	assert data.season_path(2024) == tmp_path / "play_by_play_2024.parquet"


def test_fetch_rejects_early_season() -> None:
	with pytest.raises(ValueError, match="before 2002"):
		data.fetch_season(1999)


def test_scan_without_download_raises(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	monkeypatch.setenv("HAWKES_CBB_DATA", str(tmp_path))
	with pytest.raises(FileNotFoundError):
		data.scan_pbp([2024], download=False)


def test_parse_seasons() -> None:
	assert data.parse_seasons("2019,2022-2024") == [2019, 2022, 2023, 2024]


def test_default_seasons_env(monkeypatch: pytest.MonkeyPatch) -> None:
	monkeypatch.delenv("HAWKES_CBB_SEASONS", raising=False)
	assert data.default_seasons() == [2023, 2024, 2025]
	monkeypatch.setenv("HAWKES_CBB_SEASONS", "2020-2021")
	assert data.default_seasons() == [2020, 2021]


def test_current_season() -> None:
	assert data.current_season(date(2026, 12, 1)) == 2027
	assert data.current_season(date(2027, 3, 15)) == 2027
	assert data.current_season(date(2026, 10, 31)) == 2026  # offseason: last season
