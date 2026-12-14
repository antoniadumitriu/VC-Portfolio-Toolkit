"""
followon.py: Follow-on round forecasting from a holder-level cap table.

founder.py models a company by share class. This module adds who holds each
class, so one investor ("our fund") can be followed through future rounds:
how much pro rata each round offers, what ownership each follow-on strategy
keeps, and what every holder receives at an exit.

The mechanics are founder.py's: each future round is priced with
``price_round`` (option pool top-ups, SAFE and note conversion, antidilution)
and exits are split with ``waterfall``. Within a class, every holder shares
pro rata, so a holder's payout is the class payout times their share of it.

Conventions follow Dave Lishego, *The Founder's Guide to VC Finance* (2017):

* Pro rata is the NVCA definition: fully diluted ownership immediately before
  the round times the round size (ch. 4 and 5). Pool top-ups and converting
  SAFEs still dilute a fund that takes its full pro rata.
* Unless a round says otherwise it uses the book's most common terms: option
  pool refresh and note conversion in the pre-money (ch. 6), 1x
  non-participating preferred, broad-based weighted average antidilution,
  and seniority over earlier rounds (ch. 5).
* Exit waterfalls leave out unissued options in the pool, which nobody owns
  at a sale (ch. 3, Example 3.8). Granted options count as exercised and
  their strike proceeds are ignored.
* Note interest is simple, on a 365-day year (ch. 4).

Depends on: founder.py.
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass, replace
from typing import Literal, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from vc_portfolio.founder import (
    FOUNDERS,
    OPTION_POOL,
    OTHER_COMMON,
    CapTable,
    Conversion,
    Convertible,
    FloatArray,
    RoundInputError,
    RoundTerms,
    ShareClass,
    price_round,
    waterfall,
)


class CapTableError(RoundInputError):
    """Raised when an uploaded cap table cannot be read."""


Strategy = Literal["planned", "pro_rata", "none"]
STRATEGIES: dict[str, str] = {
    "planned": "Planned checks",
    "pro_rata": "Full pro rata",
    "none": "No follow-ons",
}

OUR_FUND = "Our fund"
GROUP_FOUNDERS = "Founders"
GROUP_TEAM = "Employees and pool"
GROUP_OTHER = "Other existing investors"
GROUP_NEW = "New round investors"
GROUPS = (OUR_FUND, GROUP_FOUNDERS, GROUP_TEAM, GROUP_OTHER, GROUP_NEW)

FOUNDER, EMPLOYEE, POOL, INVESTOR, OTHER = "Founder", "Employee", "Pool", "Investor", "Other"
NEW_INVESTOR = "New investor"
POOL_HOLDER = "Unissued option pool"

_HOLDER_TYPES = {
    "founder": FOUNDER, "founders": FOUNDER, "cofounder": FOUNDER,
    "employee": EMPLOYEE, "employees": EMPLOYEE, "advisor": EMPLOYEE,
    "pool": POOL, "optionpool": POOL,
    "investor": INVESTOR, "investors": INVESTOR, "vc": INVESTOR, "angel": INVESTOR,
    "other": OTHER,
}
_CLASS_TYPES = {
    "common": "common", "commonstock": "common", "ordinary": "common",
    "options": "options", "option": "options", "grantedoptions": "options",
    "optionpool": "pool", "pool": "pool", "unissuedpool": "pool",
    "unissuedoptionpool": "pool", "unissuedoptions": "pool",
    "preferred": "preferred", "preferredstock": "preferred", "preference": "preferred",
}
_PARTICIPATION = {
    "": "none", "nonparticipating": "none", "none": "none", "no": "none",
    "participating": "full", "fullyparticipating": "full", "full": "full",
    "capped": "capped", "participatingcapped": "capped", "cappedparticipation": "capped",
}
_ANTI_DILUTION = {
    "": "broad", "broadbased": "broad", "broad": "broad",
    "broadbasedweightedaverage": "broad",
    "narrowbased": "narrow", "narrow": "narrow", "narrowbasedweightedaverage": "narrow",
    "fullratchet": "full_ratchet", "ratchet": "full_ratchet", "none": "none",
}
_KINDS = {
    "postmoneysafe": "post_money_safe", "safe": "post_money_safe",
    "premoneysafe": "pre_money_safe",
    "convertiblenote": "note", "note": "note", "convertible": "note",
}


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Holding:
    """Shares of one security held by one holder.

    ``security`` is a preferred class name, or one of founder.py's common
    buckets (FOUNDERS, OTHER_COMMON, OPTION_POOL). Preferred shares are counted
    before any antidilution adjustment, so a holder's slice of a class stays
    fixed while the class's as-converted count moves.
    """

    holder: str
    holder_type: str
    security: str
    shares: float
    invested: float = 0.0


@dataclass(frozen=True)
class HeldConvertible:
    holder: str
    holder_type: str
    convertible: Convertible
    issue_date: Optional[pd.Timestamp] = None


@dataclass(frozen=True)
class PlannedRound:
    name: str
    raise_amount: float
    pre_money: float
    date: Optional[pd.Timestamp] = None
    pool_target: float = 0.0
    our_check: float = 0.0
    probability: float = 1.0
    liquidation_multiple: float = 1.0
    participation: str = "none"
    participation_cap: float = 3.0
    anti_dilution: str = "broad"
    pari_passu: bool = False
    pool_in_pre_money: bool = True


@dataclass(frozen=True)
class CapTableModel:
    """A parsed cap table with the rounds expected next."""

    cap: CapTable
    holdings: tuple[Holding, ...]
    convertibles: tuple[HeldConvertible, ...]
    rounds: tuple[PlannedRound, ...]
    last_price: float
    as_of: Optional[pd.Timestamp] = None
    notes: tuple[str, ...] = ()

    @property
    def holders(self) -> list[str]:
        names = [h.holder for h in self.holdings] + [c.holder for c in self.convertibles]
        return list(dict.fromkeys(names))

    @property
    def investors(self) -> list[str]:
        names = [h.holder for h in self.holdings if h.holder_type == INVESTOR]
        names += [c.holder for c in self.convertibles if c.holder_type == INVESTOR]
        return list(dict.fromkeys(names))


@dataclass(frozen=True)
class Stage:
    """The cap table at one point: today, or right after a future round."""

    label: str
    cap: CapTable
    holdings: tuple[Holding, ...]
    price: float
    date: Optional[pd.Timestamp] = None
    raise_amount: float = 0.0
    pre_money: float = 0.0
    our_check: float = 0.0
    pro_rata: float = 0.0
    probability: float = 1.0
    conversions: tuple[Conversion, ...] = ()
    new_options: float = 0.0

    @property
    def post_money(self) -> float:
        return self.price * self.cap.fully_diluted


# ---------------------------------------------------------------------------
# Reading a workbook
# ---------------------------------------------------------------------------


def _key(value: object) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def _text(value: object) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return str(value).strip()


def _num(value: object, default: Optional[float] = None) -> Optional[float]:
    """A number from a cell: accepts $, commas, a trailing x, and percent signs."""
    if value is None:
        return default
    if isinstance(value, str):
        text = value.strip().replace("$", "").replace(",", "")
        percent = text.endswith("%")
        text = text.rstrip("%").rstrip("xX").strip()
        if not text:
            return default
        try:
            number = float(text)
        except ValueError:
            return default
        return number / 100 if percent else number
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return default if np.isnan(number) else number


def _fraction(value: object, default: float = 0.0) -> float:
    """A rate given as 0.2, 20 or '20%'."""
    number = _num(value)
    if number is None:
        return default
    return number / 100 if number > 1 else number


def _date(value: object) -> Optional[pd.Timestamp]:
    if not _text(value):
        return None
    stamp = pd.to_datetime(str(value) if not isinstance(value, pd.Timestamp) else value, errors="coerce")
    return None if pd.isna(stamp) else pd.Timestamp(stamp)


def _years(start: Optional[pd.Timestamp], end: Optional[pd.Timestamp]) -> float:
    if start is None or end is None:
        return 0.0
    return max(0.0, (end - start).days / 365)


def _column(df: pd.DataFrame, *aliases: str, sheet: str = "", required: bool = False) -> Optional[str]:
    lookup = {_key(c): c for c in df.columns}
    for alias in aliases:
        if _key(alias) in lookup:
            return lookup[_key(alias)]
    if required:
        raise CapTableError(f"{sheet}: needs a '{aliases[0]}' column")
    return None


def _cell(row: Mapping[str, object], column: Optional[str]) -> object:
    return row.get(column) if column is not None else None


def read_workbook(data: bytes, filename: str = "cap_table.xlsx") -> dict[str, Optional[pd.DataFrame]]:
    """Split an upload into cap table, SAFE/note and future round tables.

    A CSV holds only the cap table. In a workbook, sheets are found by name
    ("Cap Table", "SAFEs & Notes", "Future Rounds"); missing ones are None.
    """
    if filename.lower().endswith(".csv"):
        return {"cap": pd.read_csv(io.BytesIO(data)), "safes": None, "rounds": None}
    try:
        sheets = pd.read_excel(io.BytesIO(data), sheet_name=None)
    except Exception as error:  # noqa: BLE001 - surfaced to the user as text
        raise CapTableError(f"Could not read the workbook: {error}") from error

    def find(*keys: str) -> Optional[pd.DataFrame]:
        for name, frame in sheets.items():
            if any(k in _key(name) for k in keys):
                return frame
        return None

    cap = find("captable", "capitalization", "shareholders")
    if cap is None:
        cap = next(
            (f for f in sheets.values() if _column(f, "Shares", "Share count") is not None), None
        )
    if cap is None:
        raise CapTableError("No cap table sheet found: name one 'Cap Table'")
    return {"cap": cap, "safes": find("safe", "note", "convertible"), "rounds": find("round", "forecast")}


def _holder_type(raw: str, class_type: str) -> str:
    if raw:
        known = _HOLDER_TYPES.get(_key(raw))
        if known:
            return known
    return {"pool": POOL, "options": EMPLOYEE, "preferred": INVESTOR}.get(class_type, OTHER)


def parse_cap_table(df: pd.DataFrame) -> tuple[CapTable, tuple[Holding, ...], float, Optional[pd.Timestamp], list[str]]:
    """Build the class-level cap table and the holder ledger from one sheet."""
    sheet = "Cap Table"
    c_holder = _column(df, "Holder", "Name", "Shareholder", "Stakeholder", sheet=sheet, required=True)
    c_type = _column(df, "Holder type", "Type", "Category")
    c_class = _column(df, "Share class", "Class", "Security", "Series", sheet=sheet, required=True)
    c_ctype = _column(df, "Class type", "Security type", "Kind", sheet=sheet, required=True)
    c_shares = _column(df, "Shares", "Share count", "Number of shares", sheet=sheet, required=True)
    c_price = _column(df, "Price / share ($)", "Price per share ($)", "Price per share", "Price / share", "Price", "Issue price", "Original issue price")
    c_liq = _column(df, "Liq. pref (x)", "Liquidation preference", "Liq pref", "Liquidation multiple", "Liq. pref")
    c_part = _column(df, "Participation")
    c_pcap = _column(df, "Participation cap (x)", "Participation cap", "Cap (x)")
    c_senior = _column(df, "Seniority", "Rank")
    c_anti = _column(df, "Anti-dilution", "Antidilution")
    c_date = _column(df, "Round date", "Date", "Issue date")

    notes: list[str] = []
    rows = []
    for number, row in enumerate(df.to_dict("records"), start=2):
        holder = _text(_cell(row, c_holder))
        raw_ctype = _text(_cell(row, c_ctype))
        if not holder or not raw_ctype:
            continue  # blank rows, totals and summary blocks
        ctype = _CLASS_TYPES.get(_key(raw_ctype))
        if ctype is None:
            raise CapTableError(
                f"Cap Table row {number}: class type '{raw_ctype}' is not one of "
                "Common, Options, Option pool or Preferred"
            )
        shares = _num(_cell(row, c_shares))
        if shares is None or shares < 0:
            raise CapTableError(f"Cap Table row {number} ({holder}): shares must be a positive number")
        if shares == 0:
            continue
        rows.append((number, row, holder, ctype, shares))
    if not rows:
        raise CapTableError("The cap table has no rows with shares")

    has_founders = any(
        ctype == "common" and _holder_type(_text(_cell(row, c_type)), ctype) == FOUNDER
        for _, row, _, ctype, _ in rows
    )
    if not has_founders:
        notes.append("No holder is marked 'Founder', so all common stock is treated as founder stock.")

    holdings: list[Holding] = []
    classes: dict[str, list[tuple[int, dict, str, str, float]]] = {}
    for number, row, holder, ctype, shares in rows:
        htype = _holder_type(_text(_cell(row, c_type)), ctype)
        if ctype == "preferred":
            name = _text(_cell(row, c_class)) or "Preferred"
            classes.setdefault(name, []).append((number, row, holder, htype, shares))
            continue
        if ctype == "pool":
            security = OPTION_POOL
        elif ctype == "common" and (htype == FOUNDER or not has_founders):
            security = FOUNDERS
        else:
            security = OTHER_COMMON
        holdings.append(Holding(holder, htype, security, shares))

    built: list[tuple[ShareClass, Optional[pd.Timestamp], bool]] = []
    for name, members in classes.items():
        first = members[0][1]
        total = sum(m[4] for m in members)
        invested = 0.0
        for number, row, holder, htype, shares in members:
            price = _num(_cell(row, c_price))
            if price is None or price <= 0:
                raise CapTableError(f"Cap Table row {number} ({holder}, {name}): preferred shares need a price per share")
            holdings.append(Holding(holder, htype, name, shares, shares * price))
            invested += shares * price
        participation = _PARTICIPATION.get(_key(_text(_cell(first, c_part))))
        if participation is None:
            raise CapTableError(f"{name}: participation must be Non-participating, Participating or Capped")
        anti = _ANTI_DILUTION.get(_key(_text(_cell(first, c_anti))))
        if anti is None:
            raise CapTableError(f"{name}: anti-dilution must be Broad-based, Narrow-based, Full ratchet or None")
        liq = _num(_cell(first, c_liq), 1.0)
        seniority = _num(_cell(first, c_senior))
        share_class = ShareClass(
            name=name,
            shares=total,
            original_price=invested / total,
            invested=invested,
            liquidation_multiple=1.0 if liq is None else liq,
            participation=participation,  # type: ignore[arg-type]
            participation_cap=_num(_cell(first, c_pcap), 3.0) or 3.0,
            seniority=int(seniority) if seniority is not None else 1,
            anti_dilution=anti,  # type: ignore[arg-type]
        )
        built.append((share_class, _date(_cell(first, c_date)), seniority is not None))

    if built and not any(given for _, _, given in built):
        # No seniority column: later rounds rank ahead, the usual outcome.
        ordered = sorted(built, key=lambda b: (b[1] or pd.Timestamp.min, b[0].original_price))
        built = [(replace(c, seniority=i), d, True) for i, (c, d, _) in enumerate(ordered, start=1)]
        notes.append("No seniority given, so later rounds are senior to earlier ones.")

    def bucket(security: str) -> float:
        return sum(h.shares for h in holdings if h.security == security)

    founders = bucket(FOUNDERS)
    if founders <= 0:
        raise CapTableError("The cap table needs some founder common stock")
    cap = CapTable(
        founders=founders,
        other_common=bucket(OTHER_COMMON),
        available_options=bucket(OPTION_POOL),
        preferred=tuple(c for c, _, _ in built),
    )
    dated = [(d, c.original_price) for c, d, _ in built if d is not None]
    if dated:
        as_of, last_price = max(dated, key=lambda item: item[0])
    else:
        as_of, last_price = None, max((c.original_price for c, _, _ in built), default=0.0)
    return cap, tuple(_merge(holdings)), float(last_price), as_of, notes


def parse_convertibles(df: Optional[pd.DataFrame]) -> tuple[HeldConvertible, ...]:
    if df is None or df.empty:
        return ()
    sheet = "SAFEs & Notes"
    c_holder = _column(df, "Holder", "Name", "Investor", sheet=sheet, required=True)
    c_type = _column(df, "Holder type")
    c_kind = _column(df, "Instrument", "Type", "Kind")
    c_amount = _column(df, "Amount ($)", "Amount", "Principal", "Investment", sheet=sheet, required=True)
    c_cap = _column(df, "Valuation cap ($)", "Valuation cap", "Cap")
    c_discount = _column(df, "Discount (%)", "Discount")
    c_interest = _column(df, "Interest (%)", "Interest", "Interest rate")
    c_date = _column(df, "Issue date", "Date")

    items: list[HeldConvertible] = []
    seen: dict[str, int] = {}
    for number, row in enumerate(df.to_dict("records"), start=2):
        holder = _text(_cell(row, c_holder))
        amount = _num(_cell(row, c_amount))
        if not holder or not amount or holder.lower() == "total":
            continue
        raw_kind = _text(_cell(row, c_kind)) or "Post-money SAFE"
        kind = _KINDS.get(_key(raw_kind))
        if kind is None:
            raise CapTableError(f"SAFEs & Notes row {number}: '{raw_kind}' is not a Post-money SAFE, Pre-money SAFE or Convertible note")
        base = f"{holder} {raw_kind}"
        seen[base] = seen.get(base, 0) + 1
        name = base if seen[base] == 1 else f"{base} {seen[base]}"
        cap = _num(_cell(row, c_cap))
        try:
            convertible = Convertible(
                name=name,
                amount=amount,
                kind=kind,  # type: ignore[arg-type]
                cap=cap if cap else None,
                discount=_fraction(_cell(row, c_discount)),
                interest_rate=_fraction(_cell(row, c_interest)),
            )
        except RoundInputError as error:
            raise CapTableError(f"SAFEs & Notes row {number}: {error}") from error
        htype = _HOLDER_TYPES.get(_key(_text(_cell(row, c_type))), INVESTOR)
        items.append(HeldConvertible(holder, htype, convertible, _date(_cell(row, c_date))))
    return tuple(items)


def parse_rounds(df: Optional[pd.DataFrame]) -> tuple[PlannedRound, ...]:
    if df is None or df.empty:
        return ()
    sheet = "Future Rounds"
    c_name = _column(df, "Round", "Name", sheet=sheet, required=True)
    c_date = _column(df, "Expected date", "Date")
    c_raise = _column(df, "Raise ($)", "Raise", "Round size", "Amount", sheet=sheet, required=True)
    c_pre = _column(df, "Pre-money ($)", "Pre-money", "Pre money", sheet=sheet, required=True)
    c_pool = _column(df, "Pool top-up target (post, %)", "Pool top-up target (%)", "Pool target", "Option pool target")
    c_check = _column(df, "Our planned check ($)", "Our check ($)", "Our check", "Planned check")
    c_prob = _column(df, "Probability round happens", "Probability (%)", "Probability")
    c_liq = _column(df, "Liq. pref (x)", "Liquidation preference", "Liq pref", "Liquidation multiple")
    c_part = _column(df, "Participation")
    c_pcap = _column(df, "Participation cap (x)", "Participation cap")
    c_senior = _column(df, "Seniority", "Rank")
    c_pool_timing = _column(df, "Pool refresh", "Pool timing", "Option pool refresh")
    c_anti = _column(df, "Anti-dilution", "Antidilution")

    rounds: list[PlannedRound] = []
    for number, row in enumerate(df.to_dict("records"), start=2):
        name = _text(_cell(row, c_name))
        if not name:
            continue
        raise_amount, pre_money = _num(_cell(row, c_raise)), _num(_cell(row, c_pre))
        if raise_amount is None and pre_money is None:
            continue  # notes or headings, not a round
        if not raise_amount or not pre_money or raise_amount <= 0 or pre_money <= 0:
            raise CapTableError(f"Future Rounds row {number} ({name}): raise and pre-money must be positive")
        pool = _fraction(_cell(row, c_pool))
        if not 0 <= pool < 1:
            raise CapTableError(f"{name}: pool target must be below 100%")
        def choice(column: Optional[str], options: Mapping[str, object], what: str) -> object:
            raw = _text(_cell(row, column))
            if _key(raw) not in options:
                raise CapTableError(f"{name}: '{raw}' is not a valid {what}")
            return options[_key(raw)]

        participation = str(choice(c_part, _PARTICIPATION, "participation"))
        liq = _num(_cell(row, c_liq), 1.0)
        cap = _num(_cell(row, c_pcap), 3.0) or 3.0
        if participation == "capped" and cap < (liq or 0):
            raise CapTableError(f"{name}: the participation cap must be at least the liquidation preference")
        rounds.append(
            PlannedRound(
                name=name,
                raise_amount=raise_amount,
                pre_money=pre_money,
                date=_date(_cell(row, c_date)),
                pool_target=pool,
                our_check=max(0.0, _num(_cell(row, c_check), 0.0) or 0.0),
                probability=min(1.0, _fraction(_cell(row, c_prob), 1.0)),
                liquidation_multiple=1.0 if liq is None else max(0.0, liq),
                participation=participation,
                participation_cap=cap,
                anti_dilution=str(choice(c_anti, _ANTI_DILUTION, "anti-dilution choice")),
                pari_passu=bool(choice(c_senior, _SENIORITY, "seniority (Senior or Pari passu)")),
                pool_in_pre_money=bool(choice(c_pool_timing, _POOL_TIMING, "pool refresh (Pre-money or Post-money)")),
            )
        )
    return tuple(rounds)


def build_model(
    cap_df: pd.DataFrame,
    safes_df: Optional[pd.DataFrame] = None,
    rounds_df: Optional[pd.DataFrame] = None,
) -> CapTableModel:
    cap, holdings, last_price, as_of, notes = parse_cap_table(cap_df)
    convertibles = parse_convertibles(safes_df)
    rounds = parse_rounds(rounds_df)
    taken = {c.name for c in cap.preferred} | {FOUNDERS, OTHER_COMMON, OPTION_POOL}
    for item in convertibles:
        if item.convertible.name in taken:
            raise CapTableError(f"'{item.convertible.name}' is used twice: rename the share class or SAFE")
        taken.add(item.convertible.name)
    for r in rounds:
        if r.name in taken:
            raise CapTableError(f"Round name '{r.name}' is already a share class: give it a new name")
        taken.add(r.name)
    if last_price <= 0 and rounds:
        last_price = rounds[0].pre_money / cap.fully_diluted
    return CapTableModel(cap, holdings, convertibles, rounds, last_price, as_of, tuple(notes))


ROUND_COLUMNS = (
    "Round", "Expected date", "Raise ($)", "Pre-money ($)",
    "Pool top-up target (post, %)", "Our planned check ($)", "Probability round happens",
    "Liq. pref (x)", "Participation", "Participation cap (x)", "Seniority",
    "Pool refresh", "Anti-dilution",
)
# The book's most common terms (Lishego ch. 5 and 6), as the rounds table spells them.
ROUND_TERM_DEFAULTS = (1.0, "Non-participating", 3.0, "Senior", "Pre-money", "Broad-based")
_SENIORITY = {"": False, "senior": False, "seniortoprior": False, "stacked": False,
              "paripassu": True, "pari": True, "equal": True, "parity": True}
_POOL_TIMING = {"": True, "premoney": True, "pre": True, "postmoney": False, "post": False}
_SERIES = ["Pre-seed", "Seed"] + [f"Series {letter}" for letter in "ABCDEFGHIJ"]

# Starting guesses when a cap table comes without planned rounds. Each round
# prices at 2.5x the last post-money and sells 20% of the company, which is
# near the middle of recent US venture step-ups and dilution per round.
DEFAULT_STEP_UP = 2.5
DEFAULT_DILUTION = 0.20
DEFAULT_MONTHS_BETWEEN = 18
DEFAULT_POOL_TARGETS = (0.10, 0.08, 0.06)
DEFAULT_PROBABILITIES = (0.70, 0.45, 0.25)
DEFAULT_FIRST_PRE_MONEY = 10_000_000.0


def _next_names(cap: CapTable, count: int) -> list[str]:
    """The series that would follow the most senior class on the cap table."""
    latest = -1
    for c in cap.preferred:
        name = c.name.lower().replace("-", " ")
        for i, series in enumerate(_SERIES):
            pattern = series.lower().replace("-", " ")
            if series == "Seed" and "pre seed" in name:
                continue
            if re.search(rf"\b{re.escape(pattern)}\b", name):
                latest = max(latest, i)
    taken = {c.name for c in cap.preferred}
    if latest < 0 and cap.preferred:
        names = [f"Next round {i}" for i in range(1, count + 1)]
    else:
        start = max(latest + 1, 0)
        names = [_SERIES[min(i, len(_SERIES) - 1)] for i in range(start, start + count)]
    return [n if n not in taken else f"{n} (new)" for n in names]


def default_rounds(
    cap_df: pd.DataFrame, safes_df: Optional[pd.DataFrame] = None, count: int = 3
) -> pd.DataFrame:
    """Editable starting guesses for the next ``count`` rounds of a cap table."""
    model = build_model(cap_df, safes_df)
    post = model.last_price * model.cap.fully_diluted
    pre = post * DEFAULT_STEP_UP if post > 0 else DEFAULT_FIRST_PRE_MONEY
    caps = [c.convertible.cap for c in model.convertibles if c.convertible.cap]
    if caps:
        pre = max(pre, max(caps) * 1.2)  # a round priced below the SAFE caps is unusual
    today = pd.Timestamp.today().normalize()
    after_last = (model.as_of or today) + pd.DateOffset(months=DEFAULT_MONTHS_BETWEEN)
    # A round that was due in the past has not happened yet: expect it soon.
    date = max(after_last, today + pd.DateOffset(months=6))
    rows = []
    for i, name in enumerate(_next_names(model.cap, count)):
        if i:
            date = date + pd.DateOffset(months=DEFAULT_MONTHS_BETWEEN)
        raise_amount = pre * DEFAULT_DILUTION / (1 - DEFAULT_DILUTION)
        rows.append(
            dict(zip(ROUND_COLUMNS, (
                name,
                date.strftime("%Y-%m"),
                float(_round_money(raise_amount)),
                float(_round_money(pre)),
                DEFAULT_POOL_TARGETS[min(i, len(DEFAULT_POOL_TARGETS) - 1)],
                0.0,
                DEFAULT_PROBABILITIES[min(i, len(DEFAULT_PROBABILITIES) - 1)],
                *ROUND_TERM_DEFAULTS,
            )))
        )
        pre = (pre + raise_amount) * DEFAULT_STEP_UP
    return pd.DataFrame(rows, columns=list(ROUND_COLUMNS))


def _round_money(value: float) -> float:
    """Two significant figures, as people quote round sizes."""
    if value <= 0:
        return 0.0
    magnitude = 10 ** (np.floor(np.log10(value)) - 1)
    return float(np.round(value / magnitude) * magnitude)


# ---------------------------------------------------------------------------
# Holder accounting
# ---------------------------------------------------------------------------


def _merge(holdings: Sequence[Holding]) -> list[Holding]:
    merged: dict[tuple[str, str], Holding] = {}
    for h in holdings:
        key = (h.holder, h.security)
        if key in merged:
            m = merged[key]
            merged[key] = replace(m, shares=m.shares + h.shares, invested=m.invested + h.invested)
        else:
            merged[key] = h
    return list(merged.values())


def security_totals(holdings: Sequence[Holding]) -> dict[str, float]:
    totals: dict[str, float] = {}
    for h in holdings:
        totals[h.security] = totals.get(h.security, 0.0) + h.shares
    return totals


def holder_shares(cap: CapTable, holdings: Sequence[Holding]) -> dict[str, float]:
    """Fully diluted, as-converted shares by holder."""
    classes = {c.name: c for c in cap.preferred}
    out: dict[str, float] = {}
    for h in holdings:
        if h.security in classes:
            c = classes[h.security]
            shares = c.as_converted * h.shares / c.shares
        else:
            shares = h.shares
        out[h.holder] = out.get(h.holder, 0.0) + shares
    return out


def ownership(stage: Stage) -> dict[str, float]:
    total = stage.cap.fully_diluted
    return {k: v / total for k, v in holder_shares(stage.cap, stage.holdings).items()}


def group_of(holding: Holding, our_fund: str) -> str:
    if holding.holder == our_fund:
        return OUR_FUND
    if holding.holder_type == NEW_INVESTOR:
        return GROUP_NEW
    if holding.holder_type == FOUNDER:
        return GROUP_FOUNDERS
    if holding.holder_type in (EMPLOYEE, POOL):
        return GROUP_TEAM
    return GROUP_OTHER


def holder_groups(holdings: Sequence[Holding], our_fund: str) -> dict[str, str]:
    return {h.holder: group_of(h, our_fund) for h in holdings}


def invested(holdings: Sequence[Holding], holder: str) -> float:
    return float(sum(h.invested for h in holdings if h.holder == holder))


# ---------------------------------------------------------------------------
# Forecasting rounds
# ---------------------------------------------------------------------------


def forecast(model: CapTableModel, our_fund: str, strategy: Strategy) -> tuple[Stage, ...]:
    """Today's cap table followed by the cap table after each planned round.

    ``strategy`` sets our fund's check in each round: the planned check from the
    rounds sheet, full pro rata, or nothing. The rest of the round goes to new
    investors. SAFEs and notes convert in the first round.
    """
    our_type = next(
        (h.holder_type for h in model.holdings if h.holder == our_fund),
        next((c.holder_type for c in model.convertibles if c.holder == our_fund), INVESTOR),
    )
    stages = [Stage("Today", model.cap, model.holdings, model.last_price, model.as_of)]
    pending = model.convertibles
    for r in model.rounds:
        prev = stages[-1]
        pro_rata = ownership(prev).get(our_fund, 0.0) * r.raise_amount
        wanted = {"planned": r.our_check, "pro_rata": pro_rata, "none": 0.0}[strategy]
        check = min(max(wanted, 0.0), r.raise_amount)
        convertibles = tuple(
            replace(item.convertible, years_outstanding=_years(item.issue_date, r.date))
            for item in pending
        )
        terms = RoundTerms(
            investment=r.raise_amount,
            pre_money=r.pre_money,
            name=r.name,
            option_pool_target=r.pool_target,
            pool_in_pre_money=r.pool_in_pre_money,
            convertibles=convertibles,
            liquidation_multiple=r.liquidation_multiple,
            participation=r.participation,  # type: ignore[arg-type]
            participation_cap=r.participation_cap,
            anti_dilution=r.anti_dilution,  # type: ignore[arg-type]
            pari_passu_with_prior=r.pari_passu,
        )
        try:
            result = price_round(prev.cap, terms)
        except RoundInputError as error:
            raise CapTableError(f"{r.name}: {error}") from error

        holdings = list(prev.holdings)
        for item, conversion in zip(pending, result.conversions):
            holdings.append(
                Holding(item.holder, item.holder_type, conversion.name, conversion.shares, item.convertible.amount)
            )
        ours = check / result.price
        if ours > 0:
            holdings.append(Holding(our_fund, our_type, r.name, ours, check))
        rest = result.investor_shares - ours
        if rest > result.investor_shares * 1e-12:
            holdings.append(
                Holding(f"{r.name} new investors", NEW_INVESTOR, r.name, rest, r.raise_amount - check)
            )
        if result.new_options > 0:
            pool_holder = next((h.holder for h in holdings if h.security == OPTION_POOL), POOL_HOLDER)
            holdings.append(Holding(pool_holder, POOL, OPTION_POOL, result.new_options))
        stages.append(
            Stage(
                label=r.name,
                cap=result.after,
                holdings=tuple(_merge(holdings)),
                price=result.price,
                date=r.date,
                raise_amount=r.raise_amount,
                pre_money=r.pre_money,
                our_check=check,
                pro_rata=pro_rata,
                probability=r.probability,
                conversions=result.conversions,
                new_options=result.new_options,
            )
        )
        pending = ()
    return tuple(stages)


# ---------------------------------------------------------------------------
# Exits
# ---------------------------------------------------------------------------


def holder_payouts(stage: Stage, exit_values: Sequence[float] | FloatArray) -> dict[str, FloatArray]:
    """Proceeds by holder at each exit value."""
    exits = np.atleast_1d(np.asarray(exit_values, dtype=float))
    by_security = waterfall(stage.cap, exits, include_unissued_pool=False).payouts
    totals = security_totals(stage.holdings)
    out: dict[str, FloatArray] = {}
    for h in stage.holdings:
        paid = by_security.get(h.security)
        if paid is None or totals[h.security] <= 0:
            continue
        share = paid * (h.shares / totals[h.security])
        out[h.holder] = out[h.holder] + share if h.holder in out else share
    return out


def class_payouts(stage: Stage, exit_value: float) -> list[tuple[str, float]]:
    """Proceeds by security at one exit, most senior class first, common last."""
    paid = waterfall(stage.cap, [exit_value], include_unissued_pool=False).payouts
    ordered = sorted(stage.cap.preferred, key=lambda c: (-c.seniority, c.name))
    rows = [(c.name, float(paid[c.name][0])) for c in ordered]
    common = sum(float(paid[k][0]) for k in (FOUNDERS, OTHER_COMMON, OPTION_POOL) if k in paid)
    rows.append(("Common and granted options", common))
    return rows


def exit_for_holder(stage: Stage, holder: str, target: float, upper: float = 1e13) -> Optional[float]:
    """Smallest exit value at which ``holder`` receives ``target``, if any."""

    def received(value: float) -> float:
        return float(holder_payouts(stage, [value]).get(holder, np.zeros(1))[0])

    if target <= 0:
        return 0.0
    if received(upper) < target:
        return None
    low, high = 0.0, upper
    for _ in range(200):
        middle = high / 2 if low == 0 else (low * high) ** 0.5
        if received(middle) >= target:
            high = middle
        else:
            low = middle
        if high - low <= max(1.0, high * 1e-9):
            break
    return high
