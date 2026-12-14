"""
Follow-on Analysis: upload a cap table and forecast the rounds ahead from an
investor's seat.

Run with the main app:
    streamlit run streamlit_app.py
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from vc_portfolio import visualization as viz
from vc_portfolio.founder import ExitAssumptions, breakpoints
from vc_portfolio.followon import (
    GROUP_FOUNDERS,
    GROUP_NEW,
    GROUP_OTHER,
    GROUP_TEAM,
    GROUPS,
    OUR_FUND,
    STRATEGIES,
    CapTableError,
    CapTableModel,
    Stage,
    build_model,
    class_payouts,
    exit_for_holder,
    forecast,
    holder_groups,
    holder_payouts,
    holder_shares,
    invested,
    ownership,
    default_rounds,
    read_workbook,
)

st.set_page_config(page_title="Follow-on Analysis", page_icon="📈", layout="wide")

M = 1_000_000.0
SAMPLE = Path(__file__).parent.parent / "examples" / "sample_cap_table.xlsx"
XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"

# Validated for the dark surface in this order (adjacent CVD and normal-vision checks pass).
GROUP_COLORS = {
    OUR_FUND: "#3987E5",
    GROUP_FOUNDERS: "#199E70",
    GROUP_TEAM: "#C98500",
    GROUP_OTHER: "#9085E9",
    GROUP_NEW: "#D95926",
}
STRATEGY_COLORS = {"planned": "#3987E5", "pro_rata": "#C98500", "none": "#9085E9"}
STRATEGY_DASH = {"planned": "solid", "pro_rata": "dash", "none": "dot"}
SURFACE = viz._VC_COLORS["background"]
MUTED = viz._VC_COLORS["text_secondary"]

# Columns the sample workbook fills with formulas: they read as blank, and the page recomputes them.
COMPUTED = {
    "invested", "fullydiluted", "postmoney", "stepupvspriorpost",
    "newmoneyownership", "ourproratatoholdstake",
}


def money(x: float) -> str:
    sign, x = ("-" if x < 0 else ""), abs(x)
    if x >= 1e9:
        return f"{sign}${x / 1e9:,.2f}B"
    if x >= 1e6:
        return f"{sign}${x / 1e6:,.1f}M"
    if x >= 1e3:
        return f"{sign}${x / 1e3:,.0f}K"
    return f"{sign}${x:,.0f}"


def chart(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch", theme=None)


def themed(fig: go.Figure, height: int = 420) -> go.Figure:
    viz._apply_vc_theme(fig)
    fig.update_layout(
        height=height,
        margin=dict(l=70, r=30, t=30, b=60),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, traceorder="normal"),
    )
    return fig


def csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode()


def _key(name: object) -> str:
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


def editable(df: pd.DataFrame | None) -> pd.DataFrame:
    """Input columns only, without blank, total or note rows."""
    if df is None:
        return pd.DataFrame()
    keep = [c for c in df.columns if not str(c).startswith("Unnamed") and _key(c).split("(")[0] not in COMPUTED]
    keep = [c for c in keep if not any(_key(c).startswith(k) for k in COMPUTED)]
    out = df[keep].copy()
    first = out.columns[0] if len(out.columns) else None
    if first is not None:
        filled = out.notna().sum(axis=1) >= 3
        out = out[filled & out[first].notna()]
        out = out[~out[first].astype(str).str.lower().str.startswith(("total", "summary"))]
    return out.reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_tables(data: bytes, name: str) -> dict[str, pd.DataFrame]:
    return {k: editable(v) for k, v in read_workbook(data, name).items()}


def our_invested(stage: Stage, model: CapTableModel, holder: str) -> float:
    """Dollars in, counting SAFEs and notes before they convert."""
    total = invested(stage.holdings, holder)
    if not stage.conversions and stage.label == "Today":
        total += sum(c.convertible.amount for c in model.convertibles if c.holder == holder)
    return total


def grouped(values: dict[str, float], groups: dict[str, str]) -> dict[str, float]:
    out = {g: 0.0 for g in GROUPS}
    for holder, value in values.items():
        out[groups.get(holder, GROUP_OTHER)] += value
    return out


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

with st.sidebar:
    st.page_link("streamlit_app.py", label="Portfolio analysis")
    st.page_link("pages/founder_round_modeler.py", label="Founder round modeler")
    st.page_link("pages/follow_on_analysis.py", label="Follow-on analysis")

    st.header("Cap table")
    source = st.radio("Start from", ["Sample cap table", "Upload a file"], key="fo_source")
    upload = None
    if source == "Upload a file":
        upload = st.file_uploader(
            "Your cap table as an Excel workbook or CSV. A SAFEs & Notes sheet is read too.",
            type=["xlsx", "xls", "csv"],
        )
    st.download_button(
        "Download the sample workbook", SAMPLE.read_bytes(),
        file_name="sample_cap_table.xlsx", mime=XLSX,
    )

st.title("Follow-on Analysis")
st.write(
    "Upload a cap table, set out the rounds you expect next, and see what each follow-on "
    "decision does to your ownership and to what you take home at an exit."
)

if source == "Upload a file" and upload is None:
    st.info(
        "Upload a workbook to begin. It works best in the sample's format: download the sample "
        "from the sidebar, replace its numbers, and upload it here."
    )
    st.stop()

data, filename = (upload.getvalue(), upload.name) if upload is not None else (SAMPLE.read_bytes(), SAMPLE.name)
digest = hashlib.sha1(data).hexdigest()[:10]
try:
    tables = load_tables(data, filename)
except CapTableError as error:
    st.error(str(error))
    st.stop()

PERCENT_COLUMNS = ("pooltopuptarget", "probability", "discount", "interest")
# Choices for the term columns of the rounds table (Lishego ch. 5 and 6).
CHOICES = {
    "Participation": ["Non-participating", "Participating", "Capped"],
    "Seniority": ["Senior", "Pari passu"],
    "Pool refresh": ["Pre-money", "Post-money"],
    "Anti-dilution": ["Broad-based", "Narrow-based", "Full ratchet", "None"],
}
CHOICE_HELP = {
    "Seniority": "Senior: paid before earlier rounds, the usual case. Pari passu: shares equally with the most senior earlier round.",
    "Pool refresh": "Pre-money: the new options dilute only existing holders, the usual case. Post-money: they dilute the new investors too.",
}


def editor(label: str, frame: pd.DataFrame, key: str, expanded: bool) -> pd.DataFrame:
    with st.expander(label, expanded=expanded):
        config = {
            c: st.column_config.NumberColumn(format="percent")
            for c in frame.columns
            if any(_key(c).startswith(p) for p in PERCENT_COLUMNS)
            and pd.api.types.is_numeric_dtype(frame[c])
            and frame[c].dropna().le(1).all()
        }
        if key == "rounds":
            for column, options in CHOICES.items():
                if column in frame.columns:
                    config[column] = st.column_config.SelectboxColumn(
                        options=options, help=CHOICE_HELP.get(column)
                    )
        return st.data_editor(
            frame, key=f"{key}_{digest}", num_rows="dynamic", hide_index=True,
            width="stretch", column_config=config,
        )


rounds_box = st.container()
cap_df = editor("Cap table today", tables["cap"], "cap", False)
safes_df = editor("SAFEs and notes", tables["safes"], "safes", False)
safes_in = safes_df if not safes_df.empty else None

rounds_given = not tables["rounds"].empty
if rounds_given:
    proposed = tables["rounds"]
else:
    try:
        proposed = default_rounds(cap_df, safes_in)
    except CapTableError as error:
        st.error(str(error))
        st.stop()
with rounds_box:
    rounds_df = editor("Next rounds to model: edit any number to try another path", proposed, "rounds", True)
    if rounds_given:
        st.caption("These rounds came from your file.")
    else:
        st.caption(
            "Starting guesses from your cap table: each round priced at 2.5x the last post-money, "
            "selling 20% of the company, about 18 months apart (the first no sooner than 6 months out). Enter your planned checks and "
            "replace any number with your own view. Add or delete rows to change the number of rounds. "
            "Terms start at the most common choices in Lishego's guide: 1x non-participating, senior "
            "to earlier rounds, pool refresh in the pre-money, broad-based anti-dilution."
        )

try:
    model = build_model(cap_df, safes_in, rounds_df if not rounds_df.empty else None)
except CapTableError as error:
    st.error(str(error))
    st.stop()
for note in model.notes:
    st.caption(note)

investors = model.investors or model.holders
default = next((i for i, h in enumerate(investors) if h.lower() in ("our fund", "us", "we")), 0)
with st.sidebar:
    st.header("Your position")
    our = st.selectbox("Your fund on this cap table", investors, index=default, key=f"our_{digest}")

try:
    paths = {k: forecast(model, our, k) for k in STRATEGIES}  # type: ignore[arg-type]
except CapTableError as error:
    st.error(str(error))
    st.stop()
labels = [s.label for s in paths["planned"]]

with st.sidebar:
    st.header("Exit")
    exit_label = st.selectbox("Company exits after", labels, index=len(labels) - 1)
    exit_idx = labels.index(exit_label)
    no_exit = st.slider("Chance of no proceeds (%)", 0, 95, 30)
    median_multiple = st.slider(
        "Median exit, as a multiple of that round's post-money", 0.25, 5.0, 1.5, 0.25
    )
    spread = st.slider("Spread of exit values", 0.3, 2.5, 1.0, 0.1)
    st.caption(
        "Exits are lognormal around the median. A spread of 1.0 puts about two thirds "
        "of exits between 0.4x and 2.7x the median."
    )

strategy = st.radio(
    "Your follow-on strategy", list(STRATEGIES), format_func=STRATEGIES.get, horizontal=True,
    help="Planned checks come from the Future rounds table. Full pro rata buys your current "
    "ownership times each round's size.",
)
stages = paths[strategy]
today = stages[0]
exit_stage = stages[exit_idx]

stake_today = ownership(today).get(our, 0.0)
founders_today = grouped(ownership(today), holder_groups(today.holdings, our))[GROUP_FOUNDERS]
a, b, c, d, e = st.columns(5)
a.metric("Post-money today", money(today.post_money))
b.metric(f"{our} ownership", f"{stake_today:.1%}")
c.metric("Invested so far", money(our_invested(today, model, our)))
d.metric("Value at last price", money(stake_today * today.post_money + sum(
    x.convertible.amount for x in model.convertibles if x.holder == our)))
e.metric("Founders today", f"{founders_today:.1%}")
if model.convertibles:
    st.caption(
        "Today's ownership leaves out SAFEs and notes: they turn into shares in the next round. "
        "Value at last price counts them at cost."
    )

tab_own, tab_follow, tab_water, tab_returns, tab_table = st.tabs(
    ["Ownership by round", "Follow-on decisions", "Exit waterfall", "Your returns", "Cap table"]
)

# ---------------------------------------------------------------------------
# Ownership by round
# ---------------------------------------------------------------------------

with tab_own:
    st.write(f"Fully diluted ownership after each round, with **{STRATEGIES[strategy].lower()}**.")
    by_stage = [grouped(ownership(s), holder_groups(s.holdings, our)) for s in stages]
    fig = go.Figure()
    for group in GROUPS:
        values = [row[group] for row in by_stage]
        if not any(values):
            continue
        name = our if group == OUR_FUND else group
        fig.add_bar(
            x=labels, y=values, name=name,
            marker=dict(color=GROUP_COLORS[group], line=dict(color=SURFACE, width=2)),
            text=[f"{v:.0%}" if v >= 0.06 else "" for v in values],
            textposition="inside", insidetextanchor="middle",
            textfont=dict(color="#FFFFFF"),
            hovertemplate=name + ": %{y:.1%}<extra></extra>",
        )
    fig.update_layout(barmode="stack", bargap=0.45)
    fig.update_yaxes(tickformat=".0%", range=[0, 1], title="Fully diluted ownership")
    chart(themed(fig))

    st.subheader(f"{our} ownership under each strategy")
    fig = go.Figure()
    for key, label in STRATEGIES.items():
        values = [ownership(s).get(our, 0.0) for s in paths[key]]
        fig.add_scatter(
            x=labels, y=values, name=label, mode="lines+markers+text",
            line=dict(color=STRATEGY_COLORS[key], width=2, dash=STRATEGY_DASH[key]),
            marker=dict(size=9, line=dict(color=SURFACE, width=2)),
            text=[""] * (len(values) - 1) + [f"{values[-1]:.1%}"],
            textposition="middle right", textfont=dict(color=viz._VC_COLORS["text"]),
            hovertemplate=label + ": %{y:.2%}<extra></extra>",
        )
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(range=[-0.3, len(labels) - 0.4])
    fig.update_yaxes(tickformat=".0%", rangemode="tozero", title="Ownership")
    chart(themed(fig, 360))

    groups_now = holder_groups(stages[-1].holdings, our)
    table = pd.DataFrame(
        [
            {"Holder": h, "Group": groups_now.get(h, GROUP_OTHER).replace(OUR_FUND, "Your fund")}
            | {s.label: ownership(s).get(h, 0.0) * 100 for s in stages}
            for h in dict.fromkeys(h.holder for s in stages for h in s.holdings)
        ]
    )
    st.dataframe(
        table, hide_index=True, width="stretch",
        column_config={s.label: st.column_config.NumberColumn(format="%.2f%%") for s in stages},
    )
    st.download_button(
        "Download ownership by round (CSV)", csv_bytes(table),
        file_name=f"ownership_{strategy}.csv", mime="text/csv",
    )

# ---------------------------------------------------------------------------
# Follow-on decisions
# ---------------------------------------------------------------------------

with tab_follow:
    if len(stages) == 1:
        st.info("Add rows to the Future rounds table to forecast follow-ons.")
    else:
        rows = []
        for prev, s in zip(stages, stages[1:]):
            rows.append(
                {
                    "Round": s.label,
                    "Date": s.date.strftime("%b %Y") if s.date is not None else "",
                    "Raise": money(s.raise_amount),
                    "Pre-money": money(s.pre_money),
                    "Post-money": money(s.post_money),
                    "Price / share": f"${s.price:,.2f}",
                    "Step-up": f"{s.price / prev.price:.1f}x" if prev.price else "",
                    "Chance it happens": f"{s.probability:.0%}",
                    "Pro rata offered": money(s.pro_rata),
                    "Your check": money(s.our_check),
                    "Share of pro rata": f"{s.our_check / s.pro_rata:.0%}" if s.pro_rata else "",
                    "Your stake after": f"{ownership(s).get(our, 0.0):.2%}",
                }
            )
        st.write(f"Each round with **{STRATEGIES[strategy].lower()}**.")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        conversions = [c for s in stages for c in s.conversions]
        if conversions:
            st.caption(
                "SAFEs and notes converting in " + stages[1].label + ": "
                + "; ".join(f"{c.name} at ${c.price:,.2f} ({c.basis})" for c in conversions) + "."
            )

        st.subheader("Follow-on checks by round")
        fig = go.Figure()
        for key, label in STRATEGIES.items():
            if key == "none":
                continue
            checks = [s.our_check for s in paths[key][1:]]
            fig.add_bar(
                x=labels[1:], y=checks, name=label,
                marker=dict(color=STRATEGY_COLORS[key], line=dict(color=SURFACE, width=2)),
                text=[money(v) for v in checks], textposition="outside",
                textfont=dict(color=viz._VC_COLORS["text"]), cliponaxis=False,
                hovertemplate=label + ": %{text}<extra></extra>",
            )
        fig.update_layout(barmode="group", bargap=0.35, bargroupgap=0.08)
        fig.update_yaxes(title="Check size", tickprefix="$", tickformat="~s")
        chart(themed(fig, 360))

        summary = []
        for key, label in STRATEGIES.items():
            path = paths[key]
            checks = sum(s.our_check for s in path[1:])
            weighted = sum(s.our_check * s.probability for s in path[1:])
            summary.append(
                {
                    "Strategy": label,
                    "Follow-on dollars": money(checks),
                    "Reserve, weighted by round odds": money(weighted),
                    "Total invested": money(our_invested(path[0], model, our) + checks),
                    f"Stake after {labels[-1]}": f"{ownership(path[-1]).get(our, 0.0):.2%}",
                }
            )
        st.subheader("Reserves needed")
        st.dataframe(pd.DataFrame(summary), hide_index=True, width="stretch")
        st.caption(
            "Pro rata is your ownership going into a round times the round's size. Even at full "
            "pro rata, pool top-ups and converting SAFEs dilute you a little. The weighted reserve "
            "multiplies each check by the chance the round happens, a common way to size reserves."
        )

# ---------------------------------------------------------------------------
# Exit waterfall
# ---------------------------------------------------------------------------

with tab_water:
    st.write(f"Who gets paid if the company is sold after **{exit_label}**, with {STRATEGIES[strategy].lower()}.")
    exit_value = st.number_input(
        "Exit value ($M)", 0.1, 1_000_000.0, float(round(exit_stage.post_money / M, 1)), 5.0,
        key=f"exit_{exit_label}_{digest}",
    ) * M

    steps = class_payouts(exit_stage, exit_value)
    fig = go.Figure(
        go.Waterfall(
            x=[name for name, _ in steps] + ["Exit value"],
            y=[value for _, value in steps] + [0],
            measure=["relative"] * len(steps) + ["total"],
            text=[money(value) for _, value in steps] + [money(exit_value)],
            textposition="outside", cliponaxis=False,
            textfont=dict(color=viz._VC_COLORS["text"]),
            increasing=dict(marker=dict(color=GROUP_COLORS[OUR_FUND])),
            totals=dict(marker=dict(color=MUTED)),
            connector=dict(line=dict(color=viz._VC_COLORS["grid"], width=1)),
            hovertemplate="%{x}: %{text}<extra></extra>",
        )
    )
    fig.update_yaxes(title="Proceeds", tickprefix="$", tickformat="~s")
    fig.update_xaxes(tickangle=-25)
    chart(themed(fig, 460).update_layout(showlegend=False, margin=dict(b=120)))
    st.caption(
        "Most senior class first, common last. A class that does better converting to common "
        "gives up its preference and is paid alongside common instead. Unissued options in the "
        "pool get nothing: nobody holds them at a sale."
    )

    top = max(exit_value * 1.5, exit_stage.post_money * 3)
    grid = np.linspace(0, top, 241)
    payouts = holder_payouts(exit_stage, grid)
    groups = holder_groups(exit_stage.holdings, our)
    fig = go.Figure()
    for group in GROUPS:
        members = [p for h, p in payouts.items() if groups.get(h, GROUP_OTHER) == group]
        if not members:
            continue
        name = our if group == OUR_FUND else group
        fig.add_scatter(
            x=grid, y=np.sum(members, axis=0), name=name, stackgroup="one", mode="lines",
            line=dict(color=GROUP_COLORS[group], width=0.5),
            fillcolor=GROUP_COLORS[group],
            hovertemplate=name + ": $%{y:,.0f}<extra></extra>",
        )
    fig.add_vline(x=exit_value, line=dict(color=viz._VC_COLORS["text"], width=1, dash="dot"))
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(title="Exit value", tickprefix="$", tickformat="~s", hoverformat="$,.0f")
    fig.update_yaxes(title="Proceeds", tickprefix="$", tickformat="~s")
    st.subheader("How every exit value is split")
    chart(themed(fig))

    at_exit = holder_payouts(exit_stage, [exit_value])
    detail = pd.DataFrame(
        [
            {
                "Holder": h,
                "Group": groups.get(h, GROUP_OTHER).replace(OUR_FUND, "Your fund"),
                "Proceeds": money(float(p[0])),
                "Share of exit": f"{p[0] / exit_value:.1%}" if exit_value else "",
                "Invested": money(invested(exit_stage.holdings, h)) if invested(exit_stage.holdings, h) else "",
                "Multiple": (
                    f"{p[0] / invested(exit_stage.holdings, h):.2f}x"
                    if invested(exit_stage.holdings, h) else ""
                ),
                "_sort": -float(p[0]),
            }
            for h, p in at_exit.items()
        ]
    ).sort_values("_sort").drop(columns="_sort")
    st.dataframe(detail, hide_index=True, width="stretch")

    events = breakpoints(exit_stage.cap, include_unissued_pool=False)
    if events:
        st.subheader("Where the split changes")
        st.dataframe(
            pd.DataFrame([{"Exit value": money(float(e["exit_value"])), "What happens": e["event"]} for e in events]),
            hide_index=True, width="stretch",
        )

# ---------------------------------------------------------------------------
# Your returns
# ---------------------------------------------------------------------------

with tab_returns:
    st.write(f"Your multiple on everything invested if the company is sold after **{exit_label}**.")
    low, high = exit_stage.post_money * 0.05, exit_stage.post_money * 20
    grid = np.logspace(np.log10(low), np.log10(high), 200)
    fig = go.Figure()
    outcomes = []
    assumptions = ExitAssumptions(no_exit / 100, median_multiple * paths["planned"][exit_idx].post_money, spread)
    draws = assumptions.draw(20_000)
    none_payout = holder_payouts(paths["none"][exit_idx], draws).get(our, np.zeros_like(draws))
    for key, label in STRATEGIES.items():
        s = paths[key][exit_idx]
        money_in = our_invested(paths[key][0], model, our) + sum(x.our_check for x in paths[key][1:exit_idx + 1])
        if money_in <= 0:
            continue
        curve = holder_payouts(s, grid).get(our, np.zeros_like(grid)) / money_in
        fig.add_scatter(
            x=grid, y=curve, name=label, mode="lines",
            line=dict(color=STRATEGY_COLORS[key], width=2, dash=STRATEGY_DASH[key]),
            hovertemplate=label + ": %{y:.2f}x<extra></extra>",
        )
        simulated = holder_payouts(s, draws).get(our, np.zeros_like(draws))
        follow = sum(x.our_check for x in paths[key][1:exit_idx + 1])
        needed = {m: exit_for_holder(s, our, m * money_in) for m in (1, 3, 5)}
        outcomes.append(
            {
                "Strategy": label,
                "Invested": money(money_in),
                "Exit for 1x": money(needed[1]) if needed[1] else "Out of reach",
                "Exit for 3x": money(needed[3]) if needed[3] else "Out of reach",
                "Exit for 5x": money(needed[5]) if needed[5] else "Out of reach",
                "Expected multiple": f"{simulated.mean() / money_in:.2f}x",
                "Chance of 3x+": f"{np.mean(simulated >= 3 * money_in):.1%}",
                "Expected multiple on follow-ons": (
                    f"{(simulated.mean() - none_payout.mean()) / follow:.2f}x" if follow else ""
                ),
            }
        )
    fig.add_vline(x=exit_stage.post_money, line=dict(color=MUTED, width=1, dash="dot"))
    fig.add_hline(y=1, line=dict(color=viz._VC_COLORS["grid"], width=1))
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(title="Exit value", type="log", tickprefix="$", tickformat="~s", hoverformat="$,.0f")
    fig.update_yaxes(title="Multiple on invested capital", ticksuffix="x", rangemode="tozero")
    chart(themed(fig))
    st.caption(f"The dotted line marks the {exit_label} post-money of {money(exit_stage.post_money)}.")

    st.dataframe(pd.DataFrame(outcomes), hide_index=True, width="stretch")
    st.caption(
        f"Expected figures use 20,000 simulated exits: a {no_exit}% chance of nothing, otherwise a "
        f"median of {money(assumptions.median_exit)}. Every strategy faces the same exits. "
        "Expected multiple on follow-ons compares each strategy with no follow-ons: what the extra "
        "dollars earn. These illustrate your assumptions; they are not forecasts."
    )

# ---------------------------------------------------------------------------
# Cap table detail
# ---------------------------------------------------------------------------

with tab_table:
    pick = st.selectbox("Cap table after", labels, index=exit_idx, key="table_stage")
    s = stages[labels.index(pick)]
    shares = holder_shares(s.cap, s.holdings)
    total = s.cap.fully_diluted
    classes = {c.name: c for c in s.cap.preferred}
    rows = []
    for h in s.holdings:
        as_converted = classes[h.security].as_converted * h.shares / classes[h.security].shares if h.security in classes else h.shares
        rows.append(
            {
                "Holder": h.holder,
                "Holder type": h.holder_type,
                "Security": h.security,
                "Shares": round(h.shares),
                "As converted": round(as_converted),
                "Fully diluted %": 100 * as_converted / total,
                "Invested": h.invested,
                "Value at round price": as_converted * s.price,
            }
        )
    detail = pd.DataFrame(rows)
    st.dataframe(
        detail, hide_index=True, width="stretch",
        column_config={
            "Shares": st.column_config.NumberColumn(format="localized"),
            "As converted": st.column_config.NumberColumn(format="localized"),
            "Fully diluted %": st.column_config.NumberColumn(format="%.2f%%"),
            "Invested": st.column_config.NumberColumn(format="dollar"),
            "Value at round price": st.column_config.NumberColumn(format="dollar"),
        },
    )
    a, b, c = st.columns(3)
    a.metric("Fully diluted shares", f"{total:,.0f}")
    b.metric("Price per share", f"${s.price:,.4f}")
    c.metric("Post-money", money(s.post_money))
    st.download_button(
        f"Download cap table after {pick} (CSV)", csv_bytes(detail),
        file_name=f"cap_table_{_key(pick)}.csv", mime="text/csv",
    )

st.divider()
st.caption(
    "For planning only, not legal, tax or investment advice. Taxes, debt, fees and option "
    "strike proceeds are ignored. Ownership is fully diluted, including the unissued pool; "
    "exit proceeds leave the unissued pool out and treat granted options as exercised. "
    "Mechanics follow Dave Lishego's The Founder's Guide to VC Finance."
)
