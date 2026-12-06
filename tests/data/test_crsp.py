"""Tests for CRSP readers: point-in-time CIK linking + daily returns.

The PERMNOs, CIKs and dates in the fixtures are synthetic.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from sp500vol.data.crsp import load_cik_links, load_crsp_returns, resolve_cik


def _links(tmp_path: Path) -> pd.DataFrame:
    df = pd.DataFrame(
        [
            # M&A succession: two disjoint CIKs split by date window.
            {
                "permno": 900001,
                "cik": "0000000111",
                "link_start": pd.Timestamp("2012-01-03"),
                "link_end": pd.Timestamp("2014-06-30"),
            },
            {
                "permno": 900001,
                "cik": "0000000112",
                "link_start": pd.Timestamp("2014-07-01"),
                "link_end": pd.NaT,
            },
            # Open-ended override window.
            {
                "permno": 900002,
                "cik": "0000000113",
                "link_start": pd.Timestamp("2012-01-03"),
                "link_end": pd.NaT,
            },
            {
                "permno": 900003,
                "cik": "0000000114",
                "link_start": pd.Timestamp("2012-01-03"),
                "link_end": pd.Timestamp("2016-06-30"),
            },
            {
                "permno": 900004,
                "cik": "0000000115",
                "link_start": pd.Timestamp("2012-01-03"),
                "link_end": pd.Timestamp("2014-02-26"),
            },
            {
                "permno": 900004,
                "cik": "0000000116",
                "link_start": pd.Timestamp("2014-02-27"),
                "link_end": pd.Timestamp("2016-11-16"),
            },
            {
                "permno": 900005,
                "cik": "0000000117",
                "link_start": pd.Timestamp("2012-01-03"),
                "link_end": pd.Timestamp("2015-07-31"),
            },
            {
                "permno": 900005,
                "cik": "0000000118",
                "link_start": pd.Timestamp("2015-08-01"),
                "link_end": pd.NaT,
            },
            {
                "permno": 900006,
                "cik": "0000000119",
                "link_start": pd.Timestamp("2012-01-03"),
                "link_end": pd.Timestamp("2013-10-01"),
            },
            {
                "permno": 900006,
                "cik": "0000000120",
                "link_start": pd.Timestamp("2013-10-02"),
                "link_end": pd.Timestamp("2016-05-27"),
            },
            {
                "permno": 900007,
                "cik": "0000000121",
                "link_start": pd.Timestamp("2012-01-03"),
                "link_end": pd.Timestamp("2016-08-31"),
            },
        ]
    )
    path = tmp_path / "crsp_cik_links.parquet"
    df.to_parquet(path, index=False)
    return load_cik_links(path)


def test_resolve_cik_point_in_time_succession(tmp_path: Path) -> None:
    links = _links(tmp_path)
    # Before the merger boundary -> the old registrant; after -> the successor.
    assert resolve_cik(900001, pd.Timestamp("2013-01-02"), links) == "0000000111"
    assert resolve_cik(900001, pd.Timestamp("2015-01-02"), links) == "0000000112"


def test_resolve_cik_open_override(tmp_path: Path) -> None:
    links = _links(tmp_path)
    assert resolve_cik(900002, pd.Timestamp("2015-01-01"), links) == "0000000113"


def test_resolve_cik_manual_reorg_overrides(tmp_path: Path) -> None:
    links = _links(tmp_path)
    assert resolve_cik(900003, pd.Timestamp("2014-12-04"), links) == "0000000114"
    assert resolve_cik(900004, pd.Timestamp("2013-12-31"), links) == "0000000115"
    assert resolve_cik(900004, pd.Timestamp("2014-03-03"), links) == "0000000116"
    assert resolve_cik(900005, pd.Timestamp("2015-07-31"), links) == "0000000117"
    assert resolve_cik(900005, pd.Timestamp("2015-08-01"), links) == "0000000118"
    assert resolve_cik(900006, pd.Timestamp("2013-10-01"), links) == "0000000119"
    assert resolve_cik(900006, pd.Timestamp("2013-10-04"), links) == "0000000120"
    assert resolve_cik(900007, pd.Timestamp("2016-08-31"), links) == "0000000121"


def test_resolve_cik_open_link_covers_future(tmp_path: Path) -> None:
    links = _links(tmp_path)
    # NaT link_end (open link, CCM 'E' sentinel) covers any later date.
    assert resolve_cik(900002, pd.Timestamp("2025-12-31"), links) == "0000000113"


def test_resolve_cik_none_outside_window_or_unknown(tmp_path: Path) -> None:
    links = _links(tmp_path)
    assert resolve_cik(900001, pd.Timestamp("1900-01-01"), links) is None
    assert resolve_cik(999999, pd.Timestamp("2015-01-01"), links) is None


def test_load_cik_links_normalizes_cik_and_permno(tmp_path: Path) -> None:
    path = tmp_path / "links.parquet"
    pd.DataFrame(
        [{"permno": 900008, "cik": "101", "link_start": "2012-03-13", "link_end": None}]
    ).to_parquet(path, index=False)
    links = load_cik_links(path)
    assert links["cik"].iloc[0] == "0000000101"  # zero-padded to 10
    assert links["permno"].dtype.kind == "i"


def test_load_crsp_returns_schema_and_upper(tmp_path: Path) -> None:
    path = tmp_path / "market_returns.parquet"
    pd.DataFrame(
        {"ticker": ["tka"], "date": [pd.Timestamp("2020-01-02")], "log_return": [0.0123]}
    ).to_parquet(path, index=False)
    out = load_crsp_returns(path)
    assert list(out.columns) == ["ticker", "date", "log_return"]
    assert out["ticker"].tolist() == ["TKA"]
