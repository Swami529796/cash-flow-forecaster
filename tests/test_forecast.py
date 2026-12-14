"""Tests for cash_forecast.py. Run with: python -m pytest"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cash_forecast as cf  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
# a small grid: 7 days early to 20 days late, in four 7-day bins: [-7..-1] [0..6] [7..13] [14..20]
SMALL = {"behaviour": {"early_days": 7, "bad_debt_days": 21, "pooling_invoices": 4, "half_life_days": 1e9}}


def history(rows):
    """rows of (customer, days late or None) for invoices all due on 1 Jan 2026."""
    due = pd.Timestamp("2026-01-01")
    return pd.DataFrame({"invoice": [f"I{i}" for i in range(len(rows))], "customer": [c for c, _ in rows],
                         "amount": 1000.0, "invoice_date": due - cf.days(30), "due_date": due,
                         "paid_date": [due + cf.days(d) if d is not None else pd.NaT for _, d in rows]})


def test_payment_chances_come_from_the_history_and_borrow_from_the_segment():
    # A: paid on the due date, 3 days late, 10 days late, never.  B: four invoices paid on the due date.
    hist = history([("A", 0), ("A", 3), ("A", 10), ("A", None), ("B", 0), ("B", 0), ("B", 0), ("B", 0)])
    no_pooling = {"behaviour": {**SMALL["behaviour"], "pooling_invoices": 0}}
    model = cf.fit_behaviour(hist, {"A": "S", "B": "S"}, pd.Timestamp("2026-12-01"), no_pooling)
    # A on its own: week of the due date 2 of 4 paid (0.5), next week 1 of the 2 left (0.5), then nothing
    assert model.hazard("A") == pytest.approx([0, 0.5, 0.5, 0])
    p_bin, never = cf.bin_pmf(model.hazard("A"))
    assert p_bin == pytest.approx([0, 0.5, 0.25, 0]) and never == pytest.approx(0.25)

    # with pooling, A gets 4 virtual invoices that behave like the segment (6 of 8 paid in the due-date week)
    model = cf.fit_behaviour(hist, {"A": "S", "B": "S"}, pd.Timestamp("2026-12-01"), SMALL)
    assert model.hazard("A")[1] == pytest.approx((2 + 4 * 0.75) / (4 + 4))           # 0.625
    assert model.own_invoices["A"] / (model.own_invoices["A"] + 4) == pytest.approx(0.5)
    # a customer with no history uses its segment, an unknown one the whole book
    assert model.hazard("New") is model.overall
    model.segment_of["C"] = "S"
    assert model.hazard("C") is model.segment_h["S"]


def test_an_invoice_still_open_counts_only_for_the_weeks_it_has_lived_through():
    grid = cf.Grid(7, 21)
    hist = history([("A", None), ("A", 3), ("A", 25)])
    obs = cf.observations(hist, pd.Timestamp("2026-01-10"), grid, 1e9)       # 9 days after the due date
    # open 9 days past due: not paid in bins 0 and 1 (up to day 6); bin 2 not finished yet, so not counted
    assert obs.n_risk.tolist()[0] == 2 and obs.event.tolist()[0] == -1
    assert obs.n_risk.tolist()[1] == 2 and obs.event.tolist()[1] == 1         # paid 3 days late: bin 1
    obs = cf.observations(hist, pd.Timestamp("2026-03-01"), grid, 1e9)
    assert obs.n_risk.tolist() == [4, 2, 4]                                   # unpaid and paid after 21 days = never
    assert obs.event.tolist() == [-1, 1, -1]


def test_an_overdue_invoice_only_keeps_what_can_still_happen():
    grid = cf.Grid(7, 21)
    pmf = cf.daily_pmf(np.array([0, 0.5, 0.5, 0]), grid)          # 50% due-date week, 25% next week, 25% never
    assert pmf.sum() == pytest.approx(1)
    later = cf.condition_on_unpaid(pmf, 7, grid)[0]               # still unpaid 7 days after the due date
    assert later[:-1][grid.days < 7].sum() == 0
    assert later[:-1].sum() == pytest.approx(0.5) and later[-1] == pytest.approx(0.5)   # never: 25% -> 50%
    assert cf.condition_on_unpaid(pmf, 400, grid)[0][-1] == 1     # far past the bad-debt limit


def test_receipts_land_in_the_right_week():
    grid = cf.Grid(7, 21)
    pmf = np.zeros(len(grid.days) + 1)
    pmf[np.flatnonzero(grid.days == 0)] = 1.0                     # always pays on the due date
    book = cf.Book(pd.DataFrame({"customer": ["A"], "source": [cf.OPEN]}), np.array([1000.0]),
                   np.array([10]), pmf[None, :], grid)            # due 10 days after the as-of date
    exp = cf.expected_receipts(book, 13)
    assert exp[0, 1] == 1000 and exp.sum() == 1000                # day 10 is in week 2
    assert cf.expected_receipts(book, 13, shift=[30])[0, 5] == 1000   # 30 days later: day 40, week 6
    half = cf.expected_receipts(book, 13, slip=(0.5, 14))[0]      # half of it slips two weeks
    assert half[1] == 500 and half[3] == 500
    # due-date method: overdue is collected in week 1, too old is treated as written off
    book.due_off = np.array([-5])
    assert cf.due_date_receipts(book, 13, 21)[0, 0] == 1000
    book.due_off = np.array([-30])
    assert cf.due_date_receipts(book, 13, 21).sum() == 0


def test_scheduled_payment_rules():
    start, end = pd.Timestamp("2027-02-01"), pd.Timestamp("2027-02-28")
    dates = lambda item: [d.strftime("%d") for d in cf.outflow_dates(item, start, end)]  # noqa: E731
    assert dates({"rule": "weekly", "weekday": "friday"}) == ["05", "12", "19", "26"]
    assert dates({"rule": "weekly", "weekday": "friday", "every": 2}) == ["05", "19"]
    assert dates({"rule": "monthly", "day": 31}) == ["28"]                       # short month
    assert dates({"rule": "monthly", "day": "last"}) == ["28"]
    assert dates({"rule": "monthly", "day": 20, "weekend": "previous"}) == ["19"]  # 20 Feb 2027 is a Saturday
    assert dates({"rule": "monthly", "day": 10, "months": [3, 6, 9, 12]}) == []    # quarterly, not February
    assert dates({"rule": "once", "date": "2027-03-05"}) == []                    # outside the forecast
    assert dates({"rule": "dates", "dates": ["2027-01-15", "2027-02-15"]}) == ["15"]
    with pytest.raises(cf.InputError):
        cf.outflow_dates({"name": "Rent", "rule": "fortnightly"}, start, end)


def test_simulation_is_repeatable_and_centred_on_the_expected_forecast():
    rng = np.random.default_rng(1)
    grid = cf.Grid(28, 180)
    n = 60
    pmf = np.vstack([cf.daily_pmf(rng.uniform(0.05, 0.4, grid.n_bins), grid) for _ in range(n)])
    book = cf.Book(pd.DataFrame({"customer": ["A"] * n, "source": [cf.OPEN] * n}), rng.uniform(1e5, 1e6, n),
                   rng.integers(-20, 60, n), pmf, grid)
    a = cf.simulate(book, 13, 3000, seed=7)
    b = cf.simulate(book, 13, 3000, seed=7)
    assert np.array_equal(a, b)
    expected = cf.expected_receipts(book, 13)[:, :13].sum(axis=0)
    assert a.mean(axis=0).sum() == pytest.approx(expected.sum(), rel=0.01)
    assert np.all(a.sum(axis=1) <= book.amount.sum() + 1e-6)


def test_bad_rows_are_reported_not_dropped_silently():
    raw = pd.DataFrame({"invoice_no": ["A1", "A1", "A2", "A3", "A4", "A5"],
                        "customer": ["X", "X", "X", "", "X", "X"],
                        "amount_rs": ["1,000", "1,000", "-250", "500", "700", "Rs 900"],
                        "invoice_date": ["2026-01-01"] * 6,
                        "due_date": ["2026-01-31", "2026-01-31", "2026-01-31", "2026-01-31", "2026-02-30", "2026-01-31"],
                        "paid_date": ["2026-02-10", "2026-02-10", "", "", "", "2025-12-20"]})
    issues = []
    cfg = cf.merge(cf.DEFAULTS, {})
    clean = cf.tidy_invoices(raw, cfg["history_columns"], cfg, "payment history", issues, with_paid=True)
    assert clean.invoice.tolist() == ["A1"] and clean.amount.tolist() == [1000.0]
    problems = " | ".join(i["problem"] for i in issues)
    for text in ("more than once", "credit note", "No customer", "not a real date", "before the invoice date"):
        assert text in problems
    assert len(issues) == 5


def test_end_to_end_on_the_sample_data(tmp_path):
    cfg = cf.load_config(ROOT / "config.yaml")
    cfg["simulation"]["runs"] = 800
    cfg["backtest"].update(forecast_dates=3, runs=200)
    result = cf.run(cfg, tmp_path, None)

    forecast = result["forecast"]
    assert len(forecast) == 13
    assert (forecast.closing_p10_rs <= forecast.closing_p50_rs).all()
    assert (forecast.closing_p50_rs <= forecast.closing_p90_rs).all()
    # the due-date method is more optimistic than the customers' real behaviour
    assert (forecast.due_date_method_closing_rs > forecast.closing_balance_rs).all()
    assert len(result["issues"]) == 9                              # every planted input problem is reported
    assert set(result["scenarios"].index) >= {"Base case", "Largest customer pays 30 days later"}
    s = result["backtest"]["summary"]
    assert s["beh_cumulative"] < s["due_cumulative"]
    assert len(result["collections"]) == 20

    sheets = load_workbook(result["workbook"], read_only=True).sheetnames
    for name in ("13-Week Forecast", "Customer Behaviour", "Collections Priority", "Backtest", "Scenarios"):
        assert name in sheets
