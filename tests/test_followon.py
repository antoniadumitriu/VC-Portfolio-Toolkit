"""Tests for holder-level cap tables and follow-on forecasting."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from vc_portfolio.founder import FOUNDERS, OPTION_POOL
from vc_portfolio.followon import (
    CapTableError,
    build_model,
    class_payouts,
    default_rounds,
    exit_for_holder,
    forecast,
    holder_payouts,
    invested,
    ownership,
    read_workbook,
    security_totals,
)

SAMPLE = Path(__file__).parent.parent / "examples" / "sample_cap_table.xlsx"
OURS = "Our Fund"


@pytest.fixture(scope="module")
def model():
    """The sample with its proposed rounds and a $2M planned check in the first."""
    tables = read_workbook(SAMPLE.read_bytes(), SAMPLE.name)
    rounds = default_rounds(tables["cap"], tables["safes"])
    rounds.loc[0, "Our planned check ($)"] = 2_000_000
    return build_model(tables["cap"], tables["safes"], rounds)


def simple_cap(**overrides) -> pd.DataFrame:
    rows = [
        {"Holder": "Ana", "Holder type": "Founder", "Share class": "Common", "Class type": "Common", "Shares": 6_000_000},
        {"Holder": "Pool", "Holder type": "Pool", "Share class": "Pool", "Class type": "Option pool", "Shares": 1_000_000},
        {"Holder": "Fund", "Holder type": "Investor", "Share class": "Seed", "Class type": "Preferred",
         "Shares": 3_000_000, "Price": 1.0},
    ]
    rows[2].update(overrides)
    return pd.DataFrame(rows)


def test_sample_parses(model) -> None:
    assert model.cap.fully_diluted == pytest.approx(13_500_000)
    assert model.last_price == pytest.approx(3.0)
    assert [r.name for r in model.rounds] == ["Series B", "Series C", "Series D"]
    assert len(model.convertibles) == 3
    assert OURS in model.investors
    assert ownership(forecast(model, OURS, "none")[0])[OURS] == pytest.approx(2_000_000 / 13_500_000)


def test_ledger_matches_cap_table(model) -> None:
    for stage in forecast(model, OURS, "planned"):
        totals = security_totals(stage.holdings)
        assert totals[FOUNDERS] == pytest.approx(stage.cap.founders)
        assert totals[OPTION_POOL] == pytest.approx(stage.cap.available_options)
        for share_class in stage.cap.preferred:
            assert totals[share_class.name] == pytest.approx(share_class.shares)
        assert sum(ownership(stage).values()) == pytest.approx(1.0)


def test_strategies_order_ownership(model) -> None:
    final = {k: ownership(forecast(model, OURS, k)[-1])[OURS] for k in ("none", "planned", "pro_rata")}
    assert final["none"] < final["planned"] < final["pro_rata"]


def test_pro_rata_holds_stake_between_clean_rounds(model) -> None:
    stages = forecast(model, OURS, "pro_rata")
    # Series C and D have no converting SAFEs; only the pool top-up dilutes.
    for prev, stage in zip(stages[1:], stages[2:]):
        assert stage.our_check == pytest.approx(ownership(prev)[OURS] * stage.raise_amount)
        assert ownership(stage)[OURS] == pytest.approx(ownership(prev)[OURS], rel=0.02)


def test_new_round_shares_split_between_us_and_new_investors(model) -> None:
    stage = forecast(model, OURS, "planned")[1]
    series_b = next(c for c in stage.cap.preferred if c.name == "Series B")
    ours = next(h for h in stage.holdings if h.holder == OURS and h.security == "Series B")
    assert ours.shares == pytest.approx(2_000_000 / stage.price)
    assert ours.invested == pytest.approx(2_000_000)
    assert security_totals(stage.holdings)["Series B"] == pytest.approx(series_b.shares)


def test_safes_convert_to_their_holders(model) -> None:
    stage = forecast(model, OURS, "none")[1]
    safe = next(h for h in stage.holdings if h.holder == OURS and "SAFE" in h.security)
    assert safe.invested == pytest.approx(750_000)
    # $60M post-money cap on 750K: 1.25% of the company before the new money.
    conversion = next(c for c in stage.conversions if c.name == safe.security)
    assert conversion.basis == "cap"


@pytest.mark.parametrize("exit_value", [1e6, 30e6, 400e6, 5e9])
def test_payouts_add_up_to_exit(model, exit_value) -> None:
    stage = forecast(model, OURS, "planned")[-1]
    paid = holder_payouts(stage, [exit_value])
    assert sum(float(v[0]) for v in paid.values()) == pytest.approx(exit_value, rel=1e-9)
    assert sum(v for _, v in class_payouts(stage, exit_value)) == pytest.approx(exit_value, rel=1e-9)


def test_senior_class_paid_first(model) -> None:
    stage = forecast(model, OURS, "planned")[-1]
    first, *_ = class_payouts(stage, 100e6)
    assert first == ("Series D", pytest.approx(100e6))


def test_exit_for_holder_hits_target(model) -> None:
    stage = forecast(model, OURS, "planned")[-1]
    target = 3 * invested(stage.holdings, OURS)
    value = exit_for_holder(stage, OURS, target)
    assert value is not None
    assert holder_payouts(stage, [value])[OURS][0] == pytest.approx(target, rel=1e-6)


def test_class_terms_and_defaults() -> None:
    m = build_model(simple_cap(Participation="Capped", **{"Participation cap (x)": 2}))
    (seed,) = m.cap.preferred
    assert seed.participation == "capped"
    assert seed.participation_cap == 2
    assert seed.liquidation_multiple == 1.0
    assert seed.anti_dilution == "broad"


def test_rounds_accept_percent_numbers() -> None:
    rounds = pd.DataFrame([{"Round": "A", "Raise": 5e6, "Pre-money": 20e6, "Pool target": 10, "Probability": "60%"}])
    m = build_model(simple_cap(), rounds_df=rounds)
    assert m.rounds[0].pool_target == pytest.approx(0.10)
    assert m.rounds[0].probability == pytest.approx(0.60)


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"Price": None}, "price per share"),
        ({"Class type": "Warrant"}, "class type"),
        ({"Participation": "Sometimes"}, "participation"),
    ],
)
def test_bad_rows_are_explained(overrides, message) -> None:
    with pytest.raises(CapTableError, match=message):
        build_model(simple_cap(**overrides))


def test_round_name_cannot_reuse_a_class() -> None:
    rounds = pd.DataFrame([{"Round": "Seed", "Raise": 5e6, "Pre-money": 20e6}])
    with pytest.raises(CapTableError, match="already a share class"):
        build_model(simple_cap(), rounds_df=rounds)


def test_payout_monotone_in_exit(model) -> None:
    stage = forecast(model, OURS, "planned")[-1]
    grid = np.linspace(0, 3e9, 301)
    ours = holder_payouts(stage, grid)[OURS]
    assert np.all(np.diff(ours) >= -1e-6)


# ---------------------------------------------------------------------------
# A cap table uploaded on its own
# ---------------------------------------------------------------------------


def test_sample_gets_proposed_rounds() -> None:
    tables = read_workbook(SAMPLE.read_bytes(), SAMPLE.name)
    assert tables["rounds"] is None
    proposed = default_rounds(tables["cap"], tables["safes"])
    assert list(proposed["Round"]) == ["Series B", "Series C", "Series D"]
    # $40.5M post-money today, stepped up 2.5x and rounded to two figures.
    assert proposed["Pre-money ($)"].iloc[0] == pytest.approx(100e6)
    assert (proposed["Pre-money ($)"].diff().dropna() > 0).all()
    assert proposed["Raise ($)"].iloc[0] == pytest.approx(25e6)
    dates = pd.to_datetime(proposed["Expected date"])
    assert dates.iloc[0] >= pd.Timestamp.today().normalize().replace(day=1)
    months = dates.dt.year * 12 + dates.dt.month
    assert list(months.diff().dropna()) == [18, 18]

    m = build_model(tables["cap"], tables["safes"], proposed)
    stages = forecast(m, OURS, "pro_rata")
    assert len(stages) == 4
    assert all(s.post_money > p.post_money for p, s in zip(stages, stages[1:]))


@pytest.mark.parametrize(
    "latest, expected",
    [("Seed", ["Series A", "Series B"]), ("Pre-seed Preferred", ["Seed", "Series A"]),
     ("Series C-1", ["Series D", "Series E"]), ("Founders Preferred", ["Next round 1", "Next round 2"])],
)
def test_proposed_round_names_follow_the_cap_table(latest, expected) -> None:
    proposed = default_rounds(simple_cap(**{"Share class": latest}), count=2)
    assert list(proposed["Round"]) == expected


def test_common_only_cap_table_gets_a_first_round() -> None:
    from vc_portfolio.followon import DEFAULT_FIRST_PRE_MONEY

    cap = simple_cap().iloc[:2]
    proposed = default_rounds(cap, count=1)
    assert proposed["Pre-money ($)"].iloc[0] == pytest.approx(DEFAULT_FIRST_PRE_MONEY)
    assert len(forecast(build_model(cap, rounds_df=proposed), "Ana", "none")) == 2


# ---------------------------------------------------------------------------
# Lishego, The Founder's Guide to VC Finance (2017), through the upload path
# ---------------------------------------------------------------------------


def wextech() -> pd.DataFrame:
    """Figure 6.1: 1,000,000 common, 12,000 granted options, 99,111 available."""
    return pd.DataFrame([
        {"Holder": "Katie", "Holder type": "Founder", "Share class": "Common", "Class type": "Common", "Shares": 600_000},
        {"Holder": "Henry", "Holder type": "Founder", "Share class": "Common", "Class type": "Common", "Shares": 400_000},
        {"Holder": "Molly", "Holder type": "Employee", "Share class": "Options", "Class type": "Options", "Shares": 12_000},
        {"Holder": "Pool", "Holder type": "Pool", "Share class": "Pool", "Class type": "Option pool", "Shares": 99_111},
    ])


@pytest.mark.parametrize(
    "timing, investor_shares, pool, price",
    [("Pre-money", 421_667, 253_000, 11.86), ("Post-money", 370_370, 243_948, 13.50)],
)
def test_pool_refresh_example_6_1(timing, investor_shares, pool, price) -> None:
    rounds = pd.DataFrame([{"Round": "Series A", "Raise": 5e6, "Pre-money": 15e6,
                            "Pool target": 0.15, "Pool refresh": timing}])
    stage = forecast(build_model(wextech(), rounds_df=rounds), "Katie", "none")[1]
    assert stage.cap.preferred[-1].shares == pytest.approx(investor_shares, abs=1)
    assert stage.cap.available_options == pytest.approx(pool, abs=1)
    assert stage.price == pytest.approx(price, abs=0.005)


def test_note_and_pool_example_6_4() -> None:
    """$300K note, 8% simple interest for 547 days, 30% discount; $3M at $7M pre, 12% pool."""
    cap = pd.DataFrame([{"Holder": "Founders", "Holder type": "Founder", "Share class": "Common",
                         "Class type": "Common", "Shares": 4_000_000}])
    notes = pd.DataFrame([{"Holder": "Noteholders", "Instrument": "Convertible note", "Amount": 300_000,
                           "Discount": 0.30, "Interest": 0.08, "Issue date": "2016-01-01"}])
    rounds = pd.DataFrame([{"Round": "Series Seed", "Expected date": "2017-07-01", "Raise": 3e6,
                            "Pre-money": 7e6, "Pool target": 0.12}])
    stage = forecast(build_model(cap, notes, rounds), "Noteholders", "none")[1]
    (conversion,) = stage.conversions
    assert conversion.amount_converted == pytest.approx(335_967, abs=1)
    assert stage.cap.fully_diluted == pytest.approx(7_518_731, abs=2)
    assert conversion.shares == pytest.approx(360_864, abs=2)
    assert ownership(stage)["Noteholders"] == pytest.approx(0.048, abs=0.0005)


def test_unissued_options_get_no_exit_proceeds() -> None:
    """Example 3.8: the waterfall ignores available options in the pool."""
    m = build_model(wextech())
    today = forecast(m, "Katie", "none")[0]
    paid = holder_payouts(today, [1_012_000.0])
    assert "Pool" not in paid
    assert paid["Katie"][0] == pytest.approx(600_000)
    assert paid["Molly"][0] == pytest.approx(12_000)


def test_round_terms_reach_the_new_class() -> None:
    rounds = pd.DataFrame([{"Round": "Series A", "Raise": 5e6, "Pre-money": 20e6, "Liq. pref (x)": 2,
                            "Participation": "Capped", "Participation cap (x)": 3,
                            "Seniority": "Pari passu", "Anti-dilution": "Full ratchet"}])
    stage = forecast(build_model(simple_cap(), rounds_df=rounds), "Fund", "none")[1]
    seed, series_a = stage.cap.preferred
    assert series_a.liquidation_multiple == 2
    assert series_a.participation == "capped"
    assert series_a.participation_cap == 3
    assert series_a.anti_dilution == "full_ratchet"
    assert series_a.seniority == seed.seniority


def test_new_rounds_are_senior_by_default() -> None:
    rounds = pd.DataFrame([{"Round": "Series A", "Raise": 5e6, "Pre-money": 20e6}])
    stage = forecast(build_model(simple_cap(), rounds_df=rounds), "Fund", "none")[1]
    seed, series_a = stage.cap.preferred
    assert series_a.seniority > seed.seniority


def test_bad_round_term_is_explained() -> None:
    rounds = pd.DataFrame([{"Round": "Series A", "Raise": 5e6, "Pre-money": 20e6, "Seniority": "Junior"}])
    with pytest.raises(CapTableError, match="seniority"):
        build_model(simple_cap(), rounds_df=rounds)
