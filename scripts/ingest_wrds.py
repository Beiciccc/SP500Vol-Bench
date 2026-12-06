"""Build canonical SP500Vol artifacts from the 5 WRDS CRSP/Compustat zips.

One-time, idempotent. Each zip holds ONE csv with a random inner name; we read
it via zipfile (do not rely on the name). Emits three artifacts:

  A. data/universe/sp500_membership.parquet   (local, git-ignored)
       schema: ticker, permno, cik, member_from, member_to, source
  B. $SP500VOL_DATA_ROOT/market/crsp/{market_returns,daily_returns}.parquet
       market_returns: ticker, date, log_return = log1p(DlyRet)
       daily_returns:  ticker, date, open, high, low, close, adj_close, volume
  C. data/universe/crsp_cik_links.parquet      (local, git-ignored)
       point-in-time PERMNO->CIK link table (CCM, wide link filters)

CRSP DlyRet is the split/dividend-adjusted total return -> log_return = log1p.
CIK is resolved point-in-time (a PERMNO can map to different CIKs across M&A).

All three are CRSP-derived and stay on the machine that holds the WRDS licence.

Usage:
    python scripts/ingest_wrds.py --wrds-dir <WRDS export directory>
"""
# ruff: noqa: E402

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from sp500vol.data.universe import validate_membership_table
from sp500vol.utils import configure_logging, get_logger
from sp500vol.utils.paths import data_path

EXTRACT_END = pd.Timestamp("2025-12-31")

# Start date for an override window that opens before the CRSP extract.
OPEN_START = pd.Timestamp("1900-01-01")

# Manual CIK windows for securities whose CCM rows point at the wrong registrant:
# the 2026 company header links a historical security to its successor. Each
# entry names the security by the ticker it traded under on ``as_of``, a trading
# day inside its 2010-2025 index membership. The PERMNO is looked up in the
# constituents export at run time (``_resolve_permno``), so no CRSP identifier is
# stored here. The windows of an entry replace all CCM rows for that PERMNO. A
# window is (cik, start, end) with the public succession dates; a start of None
# opens before the 2010 extract and an end of None is open.
#
# First Republic Bank and Signature Bank are intentionally not backfilled: both
# are FDIC document-only failures in this window, with no SEC periodic
# registrant history to add to the equity filing universe.
CIK_LINK_OVERRIDES = [
    # CBS/VIAC/PARA before the Paramount Skydance merger.
    {"ticker": "CBS", "as_of": "2010-01-04", "windows": [("0000813828", None, "2025-08-06")]},
    # Dell Inc before the 2013 go-private transaction.
    {"ticker": "DELL", "as_of": "2010-01-04", "windows": [("0000826083", None, "2013-10-31")]},
    # Mylan Inc., then Mylan N.V.
    {
        "ticker": "MYL",
        "as_of": "2010-01-04",
        "windows": [
            ("0000069499", None, "2015-02-26"),
            ("0001623613", "2015-02-27", "2020-11-16"),
        ],
    },
    # Xerox Corp before the holding-company reorganisation, then Xerox Holdings Corp.
    {
        "ticker": "XRX",
        "as_of": "2010-01-04",
        "windows": [
            ("0000108772", None, "2019-07-31"),
            ("0001770450", "2019-08-01", None),
        ],
    },
    # Computer Sciences Corp before DXC.
    {"ticker": "CSC", "as_of": "2010-01-04", "windows": [("0000023082", None, "2015-11-30")]},
    # Dow Chemical before DowDuPont.
    {"ticker": "DOW", "as_of": "2010-01-04", "windows": [("0000029915", None, "2017-08-31")]},
    # Praxair before Linde plc.
    {"ticker": "PX", "as_of": "2010-01-04", "windows": [("0000884905", None, "2018-10-30")]},
    # H.J. Heinz before Kraft Heinz.
    {"ticker": "HNZ", "as_of": "2010-01-04", "windows": [("0000046640", None, "2013-06-10")]},
    # SLM Corp before the Navient split.
    {"ticker": "SLM", "as_of": "2010-01-04", "windows": [("0001032033", None, None)]},
    # Tyco/JCI share line; CIK 833444 covers the Tyco and JCI filings.
    {"ticker": "TYC", "as_of": "2011-01-03", "windows": [("0000833444", None, None)]},
    # Walgreen Co., then Walgreens Boots Alliance.
    {
        "ticker": "WAG",
        "as_of": "2010-01-04",
        "windows": [
            ("0000104207", None, "2014-12-30"),
            ("0001618921", "2014-12-31", "2025-08-29"),
        ],
    },
    # Watson Pharmaceuticals before Actavis/Allergan.
    {"ticker": "WPI", "as_of": "2010-01-04", "windows": [("0000884629", None, "2013-01-23")]},
    # MeadWestvaco, then WRKCo Inc (the initial WestRock registrant), then WestRock Co.
    {
        "ticker": "MWV",
        "as_of": "2010-01-04",
        "windows": [
            ("0001159297", None, "2015-07-01"),
            ("0001636023", "2015-07-02", "2018-11-04"),
            ("0001732845", "2018-11-05", "2024-07-31"),
        ],
    },
    # Express Scripts Inc., then Express Scripts Holding Co.
    {
        "ticker": "ESRX",
        "as_of": "2010-01-04",
        "windows": [
            ("0000885721", None, "2012-04-05"),
            ("0001532063", "2012-04-06", "2018-12-31"),
        ],
    },
    # Perrigo Co before the Irish plc, then Perrigo Co plc.
    {
        "ticker": "PRGO",
        "as_of": "2012-01-03",
        "windows": [
            ("0000820096", None, "2013-08-27"),
            ("0001585364", "2013-08-28", None),
        ],
    },
    # Coca-Cola Enterprises before the 2010 North American transaction, then
    # Coca-Cola European Partners US.
    {
        "ticker": "CCE",
        "as_of": "2010-01-04",
        "windows": [
            ("0000804055", None, "2010-10-01"),
            ("0001491675", "2010-10-02", "2016-05-27"),
        ],
    },
    # Dr Pepper Snapple: blank CIK in CCM.
    {"ticker": "DPS", "as_of": "2010-01-04", "windows": [("0001418135", None, None)]},
    # M&A-successor backfills: CCM's 2026 header links each of these securities to
    # a single successor registrant CIK that only begins filing after the
    # 2010-2025 membership window (the successor CIK has no in-window
    # 10-K/10-Q/8-K), so without an override the old registrant, which holds all
    # in-window filings, is never queued. Each security exits the index at the
    # reorganisation, so a single old-CIK window (no successor window) is full
    # coverage.
    #
    # Cablevision Systems Corp before the Altice acquisition (CCM: successor
    # 0001702780, Optimum/Altice).
    {"ticker": "CVC", "as_of": "2011-01-03", "windows": [("0001053112", None, "2016-06-21")]},
    # Dun & Bradstreet Corp before the 2019 take-private (CCM: successor 0001799208).
    {"ticker": "DNB", "as_of": "2010-01-04", "windows": [("0001115222", None, "2019-02-08")]},
    # HollyFrontier Corp (was Holly Corp) before the HF Sinclair holding company
    # (CCM: successor 0001915657).
    {"ticker": "HFC", "as_of": "2019-01-02", "windows": [("0000048039", None, "2022-03-13")]},
    # Janus Capital Group before the Janus Henderson merger (CCM: successor 0002043380).
    {"ticker": "JNS", "as_of": "2010-01-04", "windows": [("0001065865", None, "2017-05-30")]},
    # Noble Corp (Switzerland/plc) before the 2022 Finco reorganisation (CCM:
    # successor 0001895262).
    {"ticker": "NE", "as_of": "2012-01-03", "windows": [("0001458891", None, "2022-09-30")]},
    # IMS Health Inc before the 2010 take-private (CCM: successor 0001595262).
    {"ticker": "RX", "as_of": "2010-01-04", "windows": [("0001058083", None, "2010-03-02")]},
]

STAGE1_EXITED_TOO_YOUNG_MIN_START = {
    ("CBS", "0002041610"): pd.Timestamp("2025-08-07"),
    ("CCE", "0001650107"): pd.Timestamp("2016-05-28"),
    ("CSC", "0001688568"): pd.Timestamp("2017-04-01"),
    ("DELL", "0001571996"): pd.Timestamp("2024-09-23"),
    ("DOW", "0001666700"): pd.Timestamp("2017-09-01"),
    ("ESRX", "0001532063"): pd.Timestamp("2012-04-06"),
    ("HNZ", "0001637459"): pd.Timestamp("2015-07-02"),
    ("MYL", "0001792044"): pd.Timestamp("2020-11-17"),
    ("PARA", "0002041610"): pd.Timestamp("2025-08-07"),
    ("PRGO", "0001585364"): pd.Timestamp("2013-08-28"),
    ("PX", "0001707925"): pd.Timestamp("2018-10-31"),
    ("SLM", "0001593538"): pd.Timestamp("2014-05-01"),
    ("TYC", "0001608109"): pd.Timestamp("2014-06-04"),
    ("VIAC", "0002041610"): pd.Timestamp("2025-08-07"),
    ("WAG", "0001618921"): pd.Timestamp("2014-12-31"),
    ("WPI", "0001578845"): pd.Timestamp("2013-10-01"),
    ("WRK", "0001732845"): pd.Timestamp("2018-11-05"),
    ("XRX", "0001770450"): pd.Timestamp("2019-08-01"),
}

CCM_ZIP = "ccm_csv.zip"
CONSTITUENTS_ZIP = "sp500_constituents_2010_2025_csv.zip"


def _read_zip_csv(zip_path: Path, **read_kwargs) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path) as zf:
        inner = zf.namelist()[0]
        with zf.open(inner) as fh:
            return pd.read_csv(fh, **read_kwargs)


def _zpad_cik(value: object) -> str | None:
    s = str(value).strip()
    if not s or s.lower() in {"nan", "none"}:
        return None
    s = s.split(".")[0]  # tolerate float-like "12345.0"
    return s.zfill(10) if s.isdigit() else None


def _parse_link_end(value: object) -> pd.Timestamp:
    s = str(value).strip()
    if s in {"E", "", "nan", "None", "NaT"}:
        return pd.NaT
    ts = pd.to_datetime(s, errors="coerce")
    return pd.NaT if (pd.isna(ts) or ts >= EXTRACT_END) else ts


def _resolve_permno(con: pd.DataFrame, ticker: str, as_of: str) -> int:
    """PERMNO of the security that traded as ``ticker`` in the 10 days from ``as_of``."""
    day = pd.Timestamp(as_of)
    in_window = (con["DlyCalDt"] >= day) & (con["DlyCalDt"] <= day + pd.Timedelta(days=10))
    hits = con.loc[in_window & (con["ticker"] == ticker), "permno"].unique()
    if len(hits) != 1:
        raise ValueError(
            f"CIK override {ticker} @ {as_of}: expected one PERMNO in the constituents "
            f"export, found {len(hits)}"
        )
    return int(hits[0])


def _override_frame(con: pd.DataFrame) -> pd.DataFrame:
    """CIK_LINK_OVERRIDES as PERMNO-keyed link windows, PERMNOs resolved from ``con``."""
    rows = []
    for entry in CIK_LINK_OVERRIDES:
        permno = _resolve_permno(con, entry["ticker"], entry["as_of"])
        for cik, start, end in entry["windows"]:
            rows.append(
                {
                    "permno": permno,
                    "cik": _zpad_cik(cik),
                    "link_start": OPEN_START if start is None else pd.Timestamp(start),
                    "link_end": pd.NaT if end is None else pd.Timestamp(end),
                }
            )
    overrides = pd.DataFrame(rows, columns=["permno", "cik", "link_start", "link_end"])
    overrides["permno"] = overrides["permno"].astype(int)
    overrides["link_start"] = pd.to_datetime(overrides["link_start"], errors="coerce")
    overrides["link_end"] = pd.to_datetime(overrides["link_end"], errors="coerce")
    if overrides[["permno", "cik", "link_start"]].isna().any().any():
        raise ValueError("CIK_LINK_OVERRIDES contains an invalid cik or start date")
    return overrides


def build_cik_links(ccm_zip: Path, con: pd.DataFrame, log) -> pd.DataFrame:
    """CCM -> point-in-time PERMNO->CIK link table (primary links only).

    ``con`` is the constituents export; it resolves the PERMNOs of the manual
    overrides.
    """
    raw = _read_zip_csv(
        ccm_zip,
        usecols=["GVKEY", "LPERMNO", "cik", "LINKDT", "LINKENDDT", "LINKTYPE", "LINKPRIM"],
        dtype=str,
    )
    # CCM link filter: confirmed/unconfirmed/subsidiary links + joint (J) primary
    # so dual-class (GOOG vs GOOGL, LINKPRIM=J), reorganised entities (Eaton LS,
    # Ceridian/Dayforce LX) all resolve. LD/LN duplicate/none links excluded.
    raw = raw[
        raw["LINKTYPE"].isin(["LC", "LU", "LS", "LX"]) & raw["LINKPRIM"].isin(["P", "C", "J"])
    ]
    raw["permno"] = pd.to_numeric(raw["LPERMNO"], errors="coerce")
    raw = raw.dropna(subset=["permno"])
    raw["permno"] = raw["permno"].astype(int)
    raw["cik"] = raw["cik"].map(_zpad_cik)
    # CIK is company-level (per GVKEY); secondary share-class rows (GOOG vs GOOGL,
    # FOX vs FOXA, NWS vs NWSA, DISCK vs DISCA) often leave cik blank. Backfill
    # each row's cik from the GVKEY's known cik so all share classes resolve.
    gvkey_cik = raw.dropna(subset=["cik"]).groupby("GVKEY")["cik"].first()
    raw["cik"] = raw["cik"].fillna(raw["GVKEY"].map(gvkey_cik))
    # PERMNO-level backfill for pure renames / reverse mergers: the old GVKEY's
    # cik is blank but the SAME PERMNO continues under a new GVKEY with one
    # unchanged cik (Alcoa->Arconic->Howmet 4281; MetroPCS->T-Mobile 1283699).
    # Skip PERMNOs carrying >1 distinct cik — those are genuine M&A successions
    # (Baker Hughes Inc->Co) whose point-in-time windows must stay separate.
    known = raw.dropna(subset=["cik"])
    single_cik = known.groupby("permno")["cik"].nunique()
    single_permnos = single_cik[single_cik == 1].index
    permno_cik = known.groupby("permno")["cik"].first()
    fill = raw["cik"].isna() & raw["permno"].isin(single_permnos)
    raw.loc[fill, "cik"] = raw.loc[fill, "permno"].map(permno_cik)
    raw["link_start"] = pd.to_datetime(raw["LINKDT"], errors="coerce")
    raw["link_end"] = raw["LINKENDDT"].map(_parse_link_end)

    links = raw.loc[raw["cik"].notna(), ["permno", "cik", "link_start", "link_end"]].copy()
    overrides = _override_frame(con)
    links = links[~links["permno"].isin(overrides["permno"])]
    links = pd.concat([links, overrides], ignore_index=True)
    links = links.sort_values(["permno", "link_start"]).reset_index(drop=True)
    log.info(
        "CIK links built",
        rows=len(links),
        distinct_permno=int(links["permno"].nunique()),
        open_links=int(links["link_end"].isna().sum()),
        override_permnos=int(overrides["permno"].nunique()),
        override_rows=len(overrides),
    )
    return links


def _read_constituents(con_zip: Path) -> pd.DataFrame:
    cols = [
        "PERMNO",
        "Ticker",
        "MbrStartDt",
        "MbrEndDt",
        "DlyCalDt",
        "DlyOpen",
        "DlyHigh",
        "DlyLow",
        "DlyClose",
        "DlyVol",
        "DlyRet",
    ]
    con = _read_zip_csv(con_zip, usecols=cols, dtype=str)
    con["permno"] = pd.to_numeric(con["PERMNO"], errors="coerce").astype("Int64")
    con = con.dropna(subset=["permno"])
    con["permno"] = con["permno"].astype(int)
    con["ticker"] = con["Ticker"].astype(str).str.strip().str.upper()
    for c in ["MbrStartDt", "MbrEndDt", "DlyCalDt"]:
        con[c] = pd.to_datetime(con[c], errors="coerce")
    for c in ["DlyOpen", "DlyHigh", "DlyLow", "DlyClose", "DlyVol", "DlyRet"]:
        con[c] = pd.to_numeric(con[c], errors="coerce")
    return con


def _coalesce_intervals(intervals: pd.DataFrame) -> pd.DataFrame:
    """Merge overlapping/adjacent intervals within each (ticker, cik) group.

    Dual-class share classes reuse one ticker under a single company CIK (e.g.
    Under Armour UA class A then class C), producing overlapping membership rows
    that are really one continuous span. Genuine re-entries (long gaps) stay split.
    """
    merged: list[dict] = []
    for _key, grp in intervals.groupby(["ticker", "cik"], sort=False):
        run: list[dict] = []
        for rec in grp.sort_values("member_from").to_dict("records"):
            if run:
                prev_end = run[-1]["member_to"]
                if pd.isna(prev_end) or rec["member_from"] <= prev_end + pd.Timedelta(days=1):
                    if pd.isna(prev_end) or pd.isna(rec["member_to"]):
                        run[-1]["member_to"] = pd.NaT
                    else:
                        run[-1]["member_to"] = max(prev_end, rec["member_to"])
                    continue
            run.append(dict(rec))
        merged.extend(run)
    return pd.DataFrame(merged, columns=list(intervals.columns))


def _split_membership_by_cik_windows(spells: pd.DataFrame, links: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    link_groups = {int(permno): grp.copy() for permno, grp in links.groupby("permno", sort=False)}
    for rec in spells.to_dict("records"):
        permno = int(rec["permno"])
        spell_start = pd.Timestamp(rec["member_from"]).normalize()
        spell_end = (
            EXTRACT_END if pd.isna(rec["member_to"]) else pd.Timestamp(rec["member_to"]).normalize()
        )
        sub = link_groups.get(permno)
        if sub is None or sub.empty:
            rows.append({**rec, "cik": None})
            continue

        for link in sub.sort_values("link_start").itertuples(index=False):
            link_start = pd.Timestamp(link.link_start).normalize()
            link_end = (
                EXTRACT_END if pd.isna(link.link_end) else pd.Timestamp(link.link_end).normalize()
            )
            seg_start = max(spell_start, link_start)
            seg_end = min(spell_end, link_end)
            if seg_start > seg_end:
                continue
            member_to = pd.NaT if pd.isna(rec["member_to"]) and pd.isna(link.link_end) else seg_end
            rows.append(
                {
                    "ticker": rec["ticker"],
                    "permno": permno,
                    "cik": str(link.cik).zfill(10),
                    "member_from": seg_start,
                    "member_to": member_to,
                    "source": "crsp_wrds_2010_2025",
                }
            )
    return pd.DataFrame(
        rows,
        columns=["ticker", "permno", "cik", "member_from", "member_to", "source"],
    )


def detect_stage1_exited_cik_anomalies(membership: pd.DataFrame) -> pd.DataFrame:
    """Return known exited-single-window CIK regressions from the stage-1 audit."""
    if membership.empty:
        return membership.copy()
    required = {"ticker", "cik", "member_from", "member_to"}
    if missing := required.difference(membership.columns):
        raise ValueError(f"membership missing required columns: {sorted(missing)}")

    ticker = membership["ticker"].astype("string").str.strip().str.upper()
    cik = membership["cik"].astype("string").str.strip().str.zfill(10)
    member_from = pd.to_datetime(membership["member_from"], errors="coerce")
    ended = pd.to_datetime(membership["member_to"], errors="coerce").notna()
    too_young = []
    for ticker_value, cik_value, start in zip(ticker, cik, member_from, strict=True):
        min_start = STAGE1_EXITED_TOO_YOUNG_MIN_START.get((ticker_value, cik_value))
        too_young.append(min_start is not None and pd.notna(start) and start < min_start)
    bad = pd.Series(too_young, index=membership.index)
    return membership.loc[ended & bad].copy()


def build_membership(con: pd.DataFrame, links: pd.DataFrame, log) -> pd.DataFrame:
    """One interval per PIT (PERMNO, ticker, CIK, membership-spell) segment."""
    g = con.groupby(["permno", "ticker", "MbrStartDt", "MbrEndDt"], as_index=False).agg(
        first_day=("DlyCalDt", "min"), last_day=("DlyCalDt", "max")
    )
    g["member_from"] = g[["MbrStartDt", "first_day"]].max(axis=1)
    g["member_to"] = g[["MbrEndDt", "last_day"]].min(axis=1)
    g["member_to"] = g["member_to"].where(g["member_to"] < EXTRACT_END, pd.NaT)

    out = _split_membership_by_cik_windows(g, links)
    n_nocik = int(out["cik"].isna().sum())
    if n_nocik:
        sample = out.loc[out["cik"].isna(), ["permno", "ticker"]].drop_duplicates().head(15)
        log.warning(
            "intervals with unresolved CIK (dropped)",
            count=n_nocik,
            sample=sample.to_dict("records"),
        )
    out = out.loc[
        out["cik"].notna(), ["ticker", "permno", "cik", "member_from", "member_to", "source"]
    ]
    # Coalesce dual-class ticker reuse (Under Armour UA class A then class C) and
    # adjacent spells into continuous (ticker, cik) intervals so validation passes
    # and is_member_on stays exact.
    out = _coalesce_intervals(out)
    out = out.sort_values(["ticker", "member_from"]).reset_index(drop=True)
    anomalies = detect_stage1_exited_cik_anomalies(out)
    if not anomalies.empty:
        sample = anomalies[["ticker", "permno", "cik", "member_from", "member_to"]].head(20)
        raise ValueError(
            "stage-1 exited CIK regressions remain after overrides: "
            + sample.to_dict("records").__repr__()
        )
    log.info(
        "Membership intervals built",
        rows=len(out),
        distinct_permno=int(out["permno"].nunique()),
        distinct_ticker=int(out["ticker"].nunique()),
        current_members=int(out["member_to"].isna().sum()),
    )
    return out


def build_returns(con: pd.DataFrame, log) -> tuple[pd.DataFrame, pd.DataFrame]:
    """CRSP member-day rows -> (market_returns, ohlcv) with log1p(DlyRet)."""
    df = con.rename(columns={"DlyCalDt": "date"}).copy()
    df["date"] = df["date"].dt.normalize()
    df["log_return"] = np.log1p(df["DlyRet"])

    market_returns = (
        df.loc[df["log_return"].notna(), ["ticker", "date", "log_return"]]
        .drop_duplicates(["ticker", "date"])
        .sort_values(["ticker", "date"])
        .reset_index(drop=True)
    )
    ohlcv = (
        df.assign(
            open=df["DlyOpen"],
            high=df["DlyHigh"],
            low=df["DlyLow"],
            close=df["DlyClose"],
            adj_close=df["DlyClose"],
            volume=df["DlyVol"],
        )[["ticker", "date", "open", "high", "low", "close", "adj_close", "volume"]]
        .drop_duplicates(["ticker", "date"])
        .sort_values(["ticker", "date"])
        .reset_index(drop=True)
    )
    log.info(
        "Returns store built",
        market_returns_rows=len(market_returns),
        ohlcv_rows=len(ohlcv),
        nan_log_return=int(df["log_return"].isna().sum()),
    )
    return market_returns, ohlcv


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wrds-dir", type=Path, required=True)
    parser.add_argument("--out-universe", type=Path, default=REPO_ROOT / "data" / "universe")
    args = parser.parse_args()

    try:  # .env may set SP500VOL_DATA_ROOT
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

    configure_logging("INFO")
    log = get_logger("ingest_wrds")
    args.out_universe.mkdir(parents=True, exist_ok=True)

    # Read constituents once (members + daily prices/returns)
    con = _read_constituents(args.wrds_dir / CONSTITUENTS_ZIP)
    log.info(
        "Read constituents",
        rows=len(con),
        distinct_permno=int(con["permno"].nunique()),
        date_range=f"{con['DlyCalDt'].min().date()}..{con['DlyCalDt'].max().date()}",
    )

    # C. CIK links (local, git-ignored)
    links = build_cik_links(args.wrds_dir / CCM_ZIP, con, log)
    links_path = args.out_universe / "crsp_cik_links.parquet"
    links.to_parquet(links_path, index=False)
    log.info("Wrote CIK links", path=str(links_path))

    # A. Membership (local, git-ignored), validated
    membership = build_membership(con, links, log)
    membership = validate_membership_table(membership)
    mem_path = args.out_universe / "sp500_membership.parquet"
    membership.to_parquet(mem_path, index=False)
    log.info("Wrote membership", path=str(mem_path), rows=len(membership))

    # B. Returns store (under $SP500VOL_DATA_ROOT)
    market_returns, ohlcv = build_returns(con, log)
    crsp_dir = data_path("market", "crsp")
    crsp_dir.mkdir(parents=True, exist_ok=True)
    market_returns.to_parquet(crsp_dir / "market_returns.parquet", index=False)
    ohlcv.to_parquet(crsp_dir / "daily_returns.parquet", index=False)
    log.info("Wrote returns store", dir=str(crsp_dir))

    log.info("WRDS ingest complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
