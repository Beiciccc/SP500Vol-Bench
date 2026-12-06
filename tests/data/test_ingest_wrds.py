"""Regression tests for WRDS CIK override ingestion.

All PERMNOs, CIKs and dates in the synthetic fixtures are made up; only the
override table under test (``CIK_LINK_OVERRIDES``) uses real tickers and CIKs.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest


def _load_ingest_wrds_module() -> ModuleType:
    module_path = Path(__file__).resolve().parents[2] / "scripts" / "ingest_wrds.py"
    spec = importlib.util.spec_from_file_location("ingest_wrds_for_tests", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ingest_wrds = _load_ingest_wrds_module()


class _Log:
    def info(self, *args: object, **kwargs: object) -> None:
        return None

    def warning(self, *args: object, **kwargs: object) -> None:
        return None


def test_build_membership_splits_spells_across_cik_windows() -> None:
    con = pd.DataFrame(
        [
            _constituent_day(900001, "TKA", "2012-01-03", "2016-06-30", "2012-01-03"),
            _constituent_day(900001, "TKA", "2012-01-03", "2016-06-30", "2016-06-30"),
            _constituent_day(900002, "TKB", "2012-01-03", "2016-06-30", "2012-01-03"),
            _constituent_day(900002, "TKB", "2012-01-03", "2016-06-30", "2016-06-30"),
            _constituent_day(900003, "TKC", "2012-01-03", "2016-06-30", "2012-01-03"),
            _constituent_day(900003, "TKC", "2012-01-03", "2016-06-30", "2016-06-30"),
        ]
    )
    links = pd.DataFrame(
        [
            # Adjacent windows with a closed successor window.
            _link(900001, "0000000101", "2011-01-03", "2014-03-14"),
            _link(900001, "0000000102", "2014-03-15", "2016-06-30"),
            # Adjacent windows with an open successor window.
            _link(900002, "0000000103", "2011-01-03", "2015-07-31"),
            _link(900002, "0000000104", "2015-08-01", None),
            # A switch shortly after the spell starts.
            _link(900003, "0000000105", "2011-01-03", "2012-10-01"),
            _link(900003, "0000000106", "2012-10-02", "2016-06-30"),
        ]
    )

    membership = ingest_wrds.build_membership(con, links, _Log())

    assert _cik_sequence(membership, "TKA") == ["0000000101", "0000000102"]
    assert _cik_sequence(membership, "TKB") == ["0000000103", "0000000104"]
    assert _cik_sequence(membership, "TKC") == ["0000000105", "0000000106"]
    assert membership.loc[
        (membership["ticker"] == "TKA") & (membership["cik"] == "0000000102"),
        "member_from",
    ].iloc[0] == pd.Timestamp("2014-03-15")


# ticker -> (correct old CIK, wrong successor CIK that CCM links instead).
STAGE2_BACKFILL = {
    "CVC": ("0001053112", "0001702780"),
    "DNB": ("0001115222", "0001799208"),
    "HFC": ("0000048039", "0001915657"),
    "JNS": ("0001065865", "0002043380"),
    "NE": ("0001458891", "0001895262"),
    "RX": ("0001058083", "0001595262"),
}


def _override(ticker: str) -> dict[str, object]:
    (entry,) = [e for e in ingest_wrds.CIK_LINK_OVERRIDES if e["ticker"] == ticker]
    return entry


def test_stage2_backfill_overrides_substitute_old_ciks(monkeypatch: pytest.MonkeyPatch) -> None:
    """M&A-successor backfills relabel each security's full spell to its old CIK.

    Regression for the silent zero-recovery bug: CCM's 2026 header pointed each
    of these securities at a successor CIK that files nothing in 2010-2025, so
    the old registrant was never queued. The override must restore the old CIK
    across the whole in-scope membership window and never emit the wrong
    successor CIK.
    """
    con_rows = []
    spells = {}
    for i, (ticker, (old_cik, _wrong)) in enumerate(STAGE2_BACKFILL.items()):
        entry = _override(ticker)
        assert [w[0] for w in entry["windows"]] == [old_cik]
        start = pd.Timestamp(entry["as_of"])
        end = start + pd.Timedelta(days=30)
        spells[ticker] = (start, end)
        permno = 900101 + i
        first, last = str(start.date()), str(end.date())
        con_rows.append(_constituent_day(permno, ticker, first, last, first))
        con_rows.append(_constituent_day(permno, ticker, first, last, last))
    con = pd.DataFrame(con_rows)

    # Resolve only the six backfill entries (the synthetic export holds no others).
    backfill = [e for e in ingest_wrds.CIK_LINK_OVERRIDES if e["ticker"] in STAGE2_BACKFILL]
    monkeypatch.setattr(ingest_wrds, "CIK_LINK_OVERRIDES", backfill)
    overrides = ingest_wrds._override_frame(con)
    assert sorted(overrides["permno"]) == list(range(900101, 900101 + len(STAGE2_BACKFILL)))

    membership = ingest_wrds.build_membership(con, overrides, _Log())

    wrong_ciks = {wrong for _old, wrong in STAGE2_BACKFILL.values()}
    for ticker, (old_cik, _wrong) in STAGE2_BACKFILL.items():
        rows = membership[membership["ticker"] == ticker]
        start, end = spells[ticker]
        assert _cik_sequence(membership, ticker) == [old_cik]
        assert rows["member_from"].iloc[0] == start
        assert rows["member_to"].iloc[0] == end
    assert not set(membership["cik"]).intersection(wrong_ciks)


def test_override_resolution_needs_exactly_one_permno() -> None:
    entry = _override("CVC")
    day = entry["as_of"]
    one = pd.DataFrame([_constituent_day(900201, "CVC", day, day, day)])
    with pytest.raises(ValueError, match="found 0"):
        ingest_wrds._resolve_permno(one, "DNB", day)
    assert ingest_wrds._resolve_permno(one, "CVC", day) == 900201
    two = pd.DataFrame(
        [
            _constituent_day(900201, "CVC", day, day, day),
            _constituent_day(900202, "CVC", day, day, day),
        ]
    )
    with pytest.raises(ValueError, match="found 2"):
        ingest_wrds._resolve_permno(two, "CVC", day)


def test_override_table_is_keyed_by_ticker_and_date() -> None:
    for entry in ingest_wrds.CIK_LINK_OVERRIDES:
        assert set(entry) == {"ticker", "as_of", "windows"}
        pd.Timestamp(entry["as_of"])
        starts = [w[1] for w in entry["windows"]]
        # Only the first window opens before the extract; later windows start on a
        # succession date inside it.
        assert starts[0] is None
        assert all(pd.Timestamp(s) >= pd.Timestamp("2010-01-01") for s in starts[1:])


def test_stage1_detector_flags_only_too_early_successor_ciks() -> None:
    membership = pd.DataFrame(
        [
            {
                "ticker": "XRX",
                "permno": 900301,
                "cik": "0001770450",
                "member_from": pd.Timestamp("2015-01-02"),
                "member_to": pd.Timestamp("2020-06-30"),
            },
            {
                "ticker": "XRX",
                "permno": 900301,
                "cik": "0001770450",
                "member_from": pd.Timestamp("2019-08-01"),
                "member_to": pd.Timestamp("2020-06-30"),
            },
        ]
    )

    anomalies = ingest_wrds.detect_stage1_exited_cik_anomalies(membership)

    assert anomalies["member_from"].tolist() == [pd.Timestamp("2015-01-02")]


def _constituent_day(
    permno: int,
    ticker: str,
    start: str,
    end: str,
    day: str,
) -> dict[str, object]:
    return {
        "permno": permno,
        "ticker": ticker,
        "MbrStartDt": pd.Timestamp(start),
        "MbrEndDt": pd.Timestamp(end),
        "DlyCalDt": pd.Timestamp(day),
    }


def _link(permno: int, cik: str, start: str, end: str | None) -> dict[str, object]:
    return {
        "permno": permno,
        "cik": cik,
        "link_start": pd.Timestamp(start),
        "link_end": pd.NaT if end is None else pd.Timestamp(end),
    }


def _cik_sequence(membership: pd.DataFrame, ticker: str) -> list[str]:
    rows = membership[membership["ticker"] == ticker].sort_values("member_from")
    return rows["cik"].tolist()
