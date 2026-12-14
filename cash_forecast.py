"""13-Week Cash Flow Forecaster: receipts forecast invoice by invoice from how each customer
really pays, not from the due date.

    Read       open receivables, two years of paid and unpaid invoices, the customer master
               (segments) and scheduled payments (YAML dates or recurrence rules); column names
               come from config.yaml and every bad row is reported with a reason
    Learn      for every customer, the chance of being paid in each week before or after the due
               date, and the chance of never being paid. Customers with little history borrow from
               their segment, and segments from the whole book (shrinkage, explained in the README)
    Forecast   spread every open invoice over the coming weeks with its customer's pattern
               (overdue invoices: only what can still happen), add the run-rate of new billing,
               subtract scheduled payments, and simulate a few thousand outcomes for P10/P50/P90
    Test       pretend to stand at several past dates, forecast the next 13 weeks of receipts with
               the "everyone pays on the due date" method and with this method, compare with what
               really came in
    Stress     scenarios (largest customer 30 days later, a share of receipts slipping, an extra
               payment), the first week the balance breaks the minimum buffer, and the invoices to
               chase first

Usage:
    python cash_forecast.py                                   # bundled sample data and config.yaml
    python cash_forecast.py --config my_config.yaml           # your own files and column names
    python cash_forecast.py --opening-balance 42000000 --buffer 15000000
    python cash_forecast.py --delay-customer largest --delay-days 45
    python cash_forecast.py --slip-pct 25 --slip-days 14 --extra-outflow 5000000 --extra-outflow-date 2027-01-15

Author : Swaminathan Narayanan
Repo   : https://github.com/Swami529796/cash-flow-forecaster
"""
from __future__ import annotations

import argparse
import copy
import sys
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

HERE = Path(__file__).parent
NAVY, BLUE, AMBER, GREY = "#1F4E78", "#9DB7D5", "#E08A00", "#595959"
LAKH, CRORE = 100_000, 10_000_000   # Rs 1 lakh = Rs 100,000; Rs 1 crore = Rs 10,000,000
OPEN, BILLING = "Open invoice", "New billing (run rate)"
WEEKDAYS = {name: i for i, name in enumerate(["monday", "tuesday", "wednesday", "thursday", "friday",
                                              "saturday", "sunday"])}

DEFAULTS = {
    "files": {"open_invoices": "data/open_invoices.csv", "history": "data/payment_history.csv",
              "customers": "data/customers.csv", "outflows": "data/outflows.yaml"},
    "open_invoice_columns": {"invoice": "invoice_no", "customer": "customer", "amount": "amount_rs",
                             "invoice_date": "invoice_date", "due_date": "due_date"},
    "history_columns": {"invoice": "invoice_no", "customer": "customer", "amount": "amount_rs",
                        "invoice_date": "invoice_date", "due_date": "due_date", "paid_date": "paid_date"},
    "customer_columns": {"customer": "customer", "segment": "segment"},
    "dates": {"dayfirst": False},
    "cash": {"as_of": None, "opening_balance": 0, "minimum_buffer": 0},
    "behaviour": {"early_days": 28, "bad_debt_days": 180, "pooling_invoices": 8, "half_life_days": 180,
                  "recent_days": 180, "trend_alert_days": 15},
    "forecast": {"weeks": 13, "future_billing": True, "run_rate_weeks": 13, "default_terms_days": 30},
    "simulation": {"runs": 5000, "seed": 42, "shared_delay_sd_days": 0},
    "backtest": {"enabled": True, "forecast_dates": 8, "spacing_weeks": 4, "runs": 1000, "min_history_weeks": 26},
    "collections": {"top_n": 20, "sort_by": "expected"},
    "scenarios": [],
}


class InputError(Exception):
    """A problem with the input files or settings that stops the run."""


def days(n) -> np.timedelta64:
    """A whole number of days (np.timedelta64 avoids a pandas 2.2 + NumPy 2.5 deprecation warning)."""
    return np.timedelta64(int(n), "D")


def crore(value: float) -> str:
    return f"Rs {value / CRORE:,.2f} crore"


# ------------------------------------------------------------------ settings
def merge(base: dict, extra: dict) -> dict:
    """Lay the user's settings over the defaults, section by section (lists are replaced whole)."""
    out = copy.deepcopy(base)
    for key, value in (extra or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: Path | None) -> dict:
    """Read the YAML settings; file paths in it are relative to the YAML file."""
    if path is None:
        cfg, folder = copy.deepcopy(DEFAULTS), HERE
    else:
        if not path.exists():
            raise InputError(f"Config file not found: {path}")
        cfg = merge(DEFAULTS, yaml.safe_load(path.read_text(encoding="utf-8")) or {})
        folder = path.resolve().parent
    cfg["files"] = {name: (str((folder / value).resolve()) if value else None) for name, value in cfg["files"].items()}
    return cfg


# ------------------------------------------------------------------ read the input
def issue(issues: list, source: str, row: str, problem: str, action: str) -> None:
    issues.append({"source": source, "row": row, "problem": problem, "action_taken": action})


def read_csv(path: str, what: str) -> pd.DataFrame:
    if not path or not Path(path).exists():
        raise InputError(f"{what} file not found: {path}")
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def need_columns(frame: pd.DataFrame, names: list[str], what: str) -> None:
    missing = [name for name in names if name not in frame.columns]
    if missing:
        raise InputError(f"{what} file has no column(s) {missing}. Columns found: {list(frame.columns)[:12]}. "
                         "Set the right names in the config file.")


def parse_dates(values: pd.Series, dayfirst: bool) -> pd.Series:
    text = values.astype(str).str.strip()
    return pd.to_datetime(text.where(text != ""), errors="coerce", format="mixed", dayfirst=dayfirst)


def parse_amounts(values: pd.Series) -> pd.Series:
    text = values.astype(str).str.replace(r"(?i)rs\.?|,|\s", "", regex=True)
    return pd.to_numeric(text, errors="coerce")


def tidy_invoices(raw: pd.DataFrame, cols: dict, cfg: dict, what: str, issues: list, with_paid: bool) -> pd.DataFrame:
    """Rename to standard names, parse, and drop (with a reported reason) rows that cannot be used."""
    required = ["invoice", "customer", "amount", "due_date"] + (["paid_date"] if with_paid else [])
    need_columns(raw, [cols[c] for c in required], what)
    dayfirst = bool(cfg["dates"]["dayfirst"])
    out = pd.DataFrame({"invoice": raw[cols["invoice"]].str.strip(), "customer": raw[cols["customer"]].str.strip(),
                        "amount": parse_amounts(raw[cols["amount"]]),
                        "due_text": raw[cols["due_date"]].str.strip(),
                        "due_date": parse_dates(raw[cols["due_date"]], dayfirst)})
    if cols.get("invoice_date") in raw.columns:
        out["invoice_date"] = parse_dates(raw[cols["invoice_date"]], dayfirst)
    else:
        out["invoice_date"] = pd.NaT
        issue(issues, what, "(all rows)", f"No invoice date column '{cols.get('invoice_date')}'",
              f"Invoice date taken as due date minus {cfg['forecast']['default_terms_days']} days")
    if with_paid:
        out["paid_text"] = raw[cols["paid_date"]].str.strip()
        out["paid_date"] = parse_dates(raw[cols["paid_date"]], dayfirst)

    keep = pd.Series(True, index=out.index)

    def drop(mask: pd.Series, problem, action="Row left out") -> None:
        for i in out.index[mask & keep]:
            issue(issues, what, out.invoice[i] or f"line {i + 2}",
                  problem(i) if callable(problem) else problem, action)
        keep[mask] = False

    drop(out.duplicated("invoice", keep="first") & (out.invoice != ""),
         "Invoice number appears more than once", "Second copy left out")
    drop(out.customer == "", "No customer name")
    drop(out.amount.isna(), lambda i: f"Amount '{raw[cols['amount']].iloc[i]}' is not a number")
    drop(out.amount < 0, lambda i: f"Negative amount Rs {out.amount[i]:,.0f} (a credit note)",
         "Left out; net credit notes against the customer's invoices by hand" if not with_paid
         else "Left out of the payment-behaviour history")
    drop(out.amount == 0, "Zero amount")
    if with_paid:
        drop(out.due_date.isna(), lambda i: f"Due date '{out.due_text[i]}' is blank or not a real date")
        drop(out.paid_date.isna() & (out.paid_text != ""), lambda i: f"Paid date '{out.paid_text[i]}' is not a real date")
        drop(out.paid_date < out.invoice_date,
             lambda i: f"Paid {out.paid_date[i]:%d %b %Y}, before the invoice date {out.invoice_date[i]:%d %b %Y}")
    return out[keep].drop(columns=[c for c in ("due_text", "paid_text") if c in out])


def load_customers(path: str | None, cols: dict, issues: list) -> dict:
    """customer -> segment. The file is optional: without it every customer pools with the whole book."""
    if not path or not Path(path).exists():
        issue(issues, "customers", "(file)", f"Customer master not found: {path}",
              "No segments: customers with little history are pooled with the whole book")
        return {}
    raw = read_csv(path, "Customer master")
    need_columns(raw, [cols["customer"], cols["segment"]], "Customer master")
    frame = pd.DataFrame({"customer": raw[cols["customer"]].str.strip(), "segment": raw[cols["segment"]].str.strip()})
    for name in frame.customer[frame.customer.duplicated()]:
        issue(issues, "customers", name, "Customer listed more than once", "First segment used")
    frame = frame.drop_duplicates("customer")
    return dict(zip(frame.customer, frame.segment.replace("", np.nan)))


def load_history(cfg: dict, issues: list) -> pd.DataFrame:
    raw = read_csv(cfg["files"]["history"], "Payment history")
    hist = tidy_invoices(raw, cfg["history_columns"], cfg, "payment history", issues, with_paid=True)
    hist["invoice_date"] = hist.invoice_date.fillna(hist.due_date - days(cfg["forecast"]["default_terms_days"]))
    return hist.reset_index(drop=True)


def load_open_invoices(cfg: dict, issues: list, hist: pd.DataFrame, segment_of: dict) -> pd.DataFrame:
    raw = read_csv(cfg["files"]["open_invoices"], "Open invoices")
    inv = tidy_invoices(raw, cfg["open_invoice_columns"], cfg, "open invoices", issues, with_paid=False)
    terms = typical_terms(hist, cfg)
    no_due = inv.due_date.isna()
    for i in inv.index[no_due]:
        if pd.isna(inv.invoice_date[i]):
            issue(issues, "open invoices", inv.invoice[i], "No usable due date or invoice date", "Row left out")
        else:
            t = int(terms.get(inv.customer[i], cfg["forecast"]["default_terms_days"]))
            inv.loc[i, "due_date"] = inv.invoice_date[i] + days(t)
            issue(issues, "open invoices", inv.invoice[i], "Due date blank or not a real date",
                  f"Due date set to invoice date + {t} days (the customer's usual terms)")
    inv = inv[inv.due_date.notna()].copy()
    inv["invoice_date"] = inv.invoice_date.fillna(inv.due_date - days(cfg["forecast"]["default_terms_days"]))
    known = set(hist.customer)
    for name in sorted(set(inv.customer) - known - set(segment_of)):
        issue(issues, "open invoices", name, "Customer has no payment history and is not in the customer master",
              "Forecast with the pattern of the whole book")
    return inv.reset_index(drop=True)


def typical_terms(hist: pd.DataFrame, cfg: dict) -> pd.Series:
    """Each customer's usual credit period: median days from invoice date to due date."""
    return (hist.due_date - hist.invoice_date).dt.days.groupby(hist.customer).median().round()


# ------------------------------------------------------------------ scheduled payments
def _date(value, name: str) -> pd.Timestamp:
    stamp = pd.to_datetime(str(value), errors="coerce")
    if pd.isna(stamp):
        raise InputError(f"Outflow '{name}': '{value}' is not a date (use YYYY-MM-DD)")
    return stamp.normalize()


def outflow_dates(item: dict, start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    """All dates of one scheduled payment that fall between start and end (both included)."""
    name, rule = item.get("name", "?"), str(item.get("rule", "once")).lower()
    if rule == "once":
        found = [_date(item.get("date"), name)]
    elif rule == "dates":
        found = [_date(d, name) for d in item.get("dates") or []]
    elif rule == "weekly":
        weekday = str(item.get("weekday", "monday")).lower()
        if weekday not in WEEKDAYS:
            raise InputError(f"Outflow '{name}': weekday '{weekday}' is not a day name")
        every = int(item.get("every", 1))
        anchor = _date(item["start"], name) if item.get("start") else start
        first = anchor + days((WEEKDAYS[weekday] - anchor.dayofweek) % 7)
        found = list(pd.date_range(first, end, freq=f"{7 * every}D"))
    elif rule == "monthly":
        day = item.get("day", 1)
        months = set(item.get("months") or range(1, 13))
        found = []
        for month in pd.period_range(start.to_period("M"), end.to_period("M"), freq="M"):
            if month.month in months:
                last = month.days_in_month
                found.append(pd.Timestamp(month.year, month.month, last if str(day).lower() == "last" else
                                          min(int(day), last)))
    else:
        raise InputError(f"Outflow '{name}': rule '{rule}' is not one of once, dates, weekly, monthly")
    move = str(item.get("weekend", "")).lower()
    if move in ("previous", "next"):
        step = -1 if move == "previous" else 1
        moved = []
        for d in found:
            while d.dayofweek >= 5:
                d = d + days(step)
            moved.append(d)
        found = moved
    lo = max(start, _date(item["start"], name)) if item.get("start") else start
    hi = min(end, _date(item["end"], name)) if item.get("end") else end
    return [d for d in found if lo <= d <= hi]


def load_outflows(path: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    if not path or not Path(path).exists():
        raise InputError(f"Outflows file not found: {path}")
    items = (yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}).get("outflows") or []
    rows = []
    for item in items:
        name = item.get("name")
        amount = parse_amounts(pd.Series([item.get("amount")])).iloc[0]
        if not name or pd.isna(amount) or amount <= 0:
            raise InputError(f"Outflow {item}: needs a name and a positive amount")
        for d in outflow_dates(item, start, end):
            rows.append({"date": d, "name": name, "category": item.get("category", name), "amount": float(amount)})
    return pd.DataFrame(rows, columns=["date", "name", "category", "amount"]).sort_values("date", ignore_index=True)


# ------------------------------------------------------------------ payment behaviour
@dataclass
class Grid:
    """Days relative to the due date (-28 = four weeks early ... 179), grouped in 7-day bins."""
    early: int = 28
    horizon: int = 180          # not paid within this many days after the due date = never paid

    def __post_init__(self):
        self.days = np.arange(-self.early, self.horizon)
        self.bin_of_day = (self.days + self.early) // 7
        self.n_bins = int(self.bin_of_day[-1]) + 1
        self.width = np.bincount(self.bin_of_day)
        self.bin_end = np.array([self.days[self.bin_of_day == b][-1] for b in range(self.n_bins)])


def observations(hist: pd.DataFrame, cutoff: pd.Timestamp, grid: Grid, half_life: float) -> pd.DataFrame:
    """One row per invoice: the bins it was 'at risk' of being paid in, and the bin it was paid in.

    An invoice still unpaid at the cutoff counts only for the weeks it has already lived through
    (it tells us it was NOT paid in those weeks, and nothing about later weeks).
    """
    elapsed = (cutoff - hist.due_date).dt.days.to_numpy()
    paid = (hist.paid_date.notna() & (hist.paid_date < cutoff)).to_numpy()
    late = (hist.paid_date - hist.due_date).dt.days.fillna(0).to_numpy().astype(int)
    paid_in_time = paid & (late < grid.horizon)
    paid_bin = (np.maximum(late, -grid.early) + grid.early) // 7
    never = (paid & ~paid_in_time) | (~paid & (elapsed >= grid.horizon))
    n_risk = np.where(paid_in_time, paid_bin + 1, np.searchsorted(grid.bin_end, elapsed, side="left"))
    n_risk = np.where(never, grid.n_bins, n_risk)
    return pd.DataFrame({"customer": hist.customer.to_numpy(), "n_risk": n_risk,
                         "event": np.where(paid_in_time, paid_bin, -1),
                         "weight": 0.5 ** (np.maximum(elapsed, 0) / half_life)})


def bin_counts(obs: pd.DataFrame, keys: np.ndarray, n_bins: int):
    """Weighted invoices paid (E) and at risk (R) in each bin, per group."""
    codes, labels = pd.factorize(keys)
    w, n_risk, event = obs.weight.to_numpy(), obs.n_risk.to_numpy(), obs.event.to_numpy()
    R = np.zeros((len(labels), n_bins + 1))
    np.add.at(R, (codes, 0), w)
    np.add.at(R, (codes, n_risk), -w)
    R = np.cumsum(R, axis=1)[:, :n_bins]
    E = np.zeros((len(labels), n_bins))
    m = event >= 0
    np.add.at(E, (codes[m], event[m]), w[m])
    return labels, E, R


@dataclass
class Behaviour:
    """Weekly 'hazard' per customer: the chance of being paid in a bin if not paid before it."""
    grid: Grid
    k: float
    overall: np.ndarray
    segment_h: dict = field(default_factory=dict)
    customer_h: dict = field(default_factory=dict)
    segment_of: dict = field(default_factory=dict)
    own_invoices: dict = field(default_factory=dict)

    def hazard(self, customer: str) -> np.ndarray:
        if customer in self.customer_h:
            return self.customer_h[customer]
        return self.segment_h.get(self.segment_of.get(customer), self.overall)

    def daily_pmf(self, customer: str) -> np.ndarray:
        return daily_pmf(self.hazard(customer), self.grid)


def fit_behaviour(hist: pd.DataFrame, segment_of: dict, cutoff: pd.Timestamp, cfg: dict) -> Behaviour:
    """Customer hazards shrunk towards the segment, segment hazards shrunk towards the whole book.

    shrunk = (paid + k x parent hazard) / (at risk + k): k 'virtual invoices' that behave like the parent.
    """
    b = cfg["behaviour"]
    grid = Grid(int(b["early_days"]), int(b["bad_debt_days"]))
    k = float(b["pooling_invoices"])
    obs = observations(hist, cutoff, grid, float(b["half_life_days"]))
    _, E0, R0 = bin_counts(obs, np.zeros(len(obs), dtype=int), grid.n_bins)
    overall = np.divide(E0[0], R0[0], out=np.zeros(grid.n_bins), where=R0[0] > 1e-9)
    model = Behaviour(grid, k, overall, segment_of=dict(segment_of))

    def shrink(e, r, parent):          # a bin nobody has reached keeps the parent's value
        return np.divide(e + k * parent, r + k, out=parent.copy(), where=(r + k) > 1e-9)

    segs = np.array([segment_of.get(c) if isinstance(segment_of.get(c), str) else "" for c in obs.customer], dtype=object)
    labels, E, R = bin_counts(obs, segs, grid.n_bins)
    for label, e, r in zip(labels, E, R):
        if label:
            model.segment_h[label] = shrink(e, r, overall)
    labels, E, R = bin_counts(obs, obs.customer.to_numpy(), grid.n_bins)
    for label, e, r in zip(labels, E, R):
        model.customer_h[label] = shrink(e, r, model.segment_h.get(segment_of.get(label), overall))
        model.own_invoices[label] = float(r[0])
    return model


def bin_pmf(hazard: np.ndarray) -> tuple[np.ndarray, float]:
    """Probability of being paid in each bin, and of never being paid, from the bin hazards."""
    survive = np.cumprod(1 - hazard)
    before = np.concatenate([[1.0], survive[:-1]])
    return before * hazard, float(survive[-1])


def daily_pmf(hazard: np.ndarray, grid: Grid) -> np.ndarray:
    """Spread each bin's probability evenly over its days; the last value is 'never paid'."""
    p_bin, never = bin_pmf(hazard)
    return np.append(p_bin[grid.bin_of_day] / grid.width[grid.bin_of_day], never)


def condition_on_unpaid(pmf: np.ndarray, elapsed: np.ndarray, grid: Grid) -> np.ndarray:
    """Rows of daily probabilities, given the invoice was not paid before day `elapsed` after its due date."""
    out = np.array(pmf, dtype=float, ndmin=2, copy=True)
    out[:, :-1][grid.days[None, :] < np.asarray(elapsed).reshape(-1, 1)] = 0.0
    total = out.sum(axis=1, keepdims=True)
    empty = total[:, 0] <= 1e-12
    out[empty, -1], total[empty] = 1.0, 1.0
    return out / total


# ------------------------------------------------------------------ the receipts book
@dataclass
class Book:
    """Invoices to be collected, each with its daily payment probabilities from the as-of date."""
    meta: pd.DataFrame
    amount: np.ndarray
    due_off: np.ndarray       # due date minus the as-of date, in days
    pmf: np.ndarray           # n x (grid days + 1); the last column is 'never paid'
    grid: Grid


def build_book(invoices: pd.DataFrame, model: Behaviour, as_of: pd.Timestamp, source: str = OPEN) -> Book:
    inv = invoices.reset_index(drop=True)
    due_off = (inv.due_date - as_of).dt.days.to_numpy()
    customers = inv.customer.unique()
    table = {c: model.daily_pmf(c) for c in customers}
    pmf = np.vstack([table[c] for c in inv.customer]) if len(inv) else np.zeros((0, len(model.grid.days) + 1))
    if source == OPEN:
        pmf = condition_on_unpaid(pmf, -due_off, model.grid)
    meta = inv.assign(source=source, segment=[model.segment_of.get(c) or "Unassigned" for c in inv.customer],
                      days_overdue=np.maximum(-due_off, 0))
    return Book(meta, inv.amount.to_numpy(float), due_off, pmf, model.grid)


def join_books(a: Book, b: Book) -> Book:
    return Book(pd.concat([a.meta, b.meta], ignore_index=True), np.concatenate([a.amount, b.amount]),
                np.concatenate([a.due_off, b.due_off]), np.vstack([a.pmf, b.pmf]), a.grid)


def future_billing(hist: pd.DataFrame, open_inv: pd.DataFrame, as_of: pd.Timestamp, cfg: dict) -> pd.DataFrame:
    """Invoices not raised yet: each customer's average weekly billing over the last few weeks, raised mid-week."""
    weeks, rr = int(cfg["forecast"]["weeks"]), int(cfg["forecast"]["run_rate_weeks"])
    raised = pd.concat([hist[["invoice", "customer", "amount", "invoice_date", "due_date"]],
                        open_inv[["invoice", "customer", "amount", "invoice_date", "due_date"]]]).drop_duplicates("invoice")
    recent = raised[(raised.invoice_date >= as_of - days(7 * rr)) & (raised.invoice_date < as_of)]
    weekly = recent.groupby("customer").amount.sum() / rr
    terms = typical_terms(raised, cfg)
    rows = []
    for customer, amount in weekly.items():
        t = int(terms.get(customer, cfg["forecast"]["default_terms_days"]))
        for w in range(weeks):
            raised_on = as_of + days(7 * w + 3)
            rows.append({"invoice": f"Run rate W{w + 1:02d}", "customer": customer, "amount": amount,
                         "invoice_date": raised_on, "due_date": raised_on + days(t)})
    return pd.DataFrame(rows, columns=["invoice", "customer", "amount", "invoice_date", "due_date"])


def expected_receipts(book: Book, weeks: int, shift=None, slip: tuple = (0.0, 0)) -> np.ndarray:
    """n x (weeks + 2): expected Rs per invoice in each week, then 'later', then 'never'."""
    n, grid = len(book.amount), book.grid
    shift = np.zeros(n, dtype=int) if shift is None else np.asarray(shift, dtype=int)

    def spread(extra: np.ndarray) -> np.ndarray:
        offset = book.due_off[:, None] + grid.days[None, :] + extra[:, None]
        week = np.clip(offset // 7, 0, weeks)
        flat = (np.arange(n)[:, None] * (weeks + 2) + week).ravel()
        out = np.bincount(flat, weights=book.pmf[:, :-1].ravel(), minlength=n * (weeks + 2)).reshape(n, weeks + 2)
        out[:, weeks + 1] = book.pmf[:, -1]
        return out * book.amount[:, None]

    share, slip_days = slip
    result = spread(shift)
    if share > 0:
        result = (1 - share) * result + share * spread(shift + int(slip_days))
    return result


def due_date_receipts(book: Book, weeks: int, horizon: int) -> np.ndarray:
    """The spreadsheet method: paid on the due date; overdue = collected in week 1;
    more than `horizon` days overdue = treated as written off."""
    week = np.clip(np.maximum(book.due_off, 0) // 7, 0, weeks)
    amount = np.where(book.due_off > -horizon, book.amount, 0.0)
    out = np.zeros((len(amount), weeks + 1))
    out[np.arange(len(amount)), week] = amount
    return out


def simulate(book: Book, weeks: int, runs: int, seed: int, shared_sd: float = 0.0, shift=None,
             slip: tuple = (0.0, 0), chunk: int = 200) -> np.ndarray:
    """Monte Carlo: draw a payment day (or never) for every invoice in every run. Returns runs x weeks receipts.

    shared_sd adds one random delay per run to every invoice, because customers do not pay independently
    (a slow month in the market slows everyone down).
    """
    rng = np.random.default_rng(seed)
    n, grid = len(book.amount), book.grid
    shift = np.zeros(n, dtype=int) if shift is None else np.asarray(shift, dtype=int)
    shared = np.rint(rng.normal(0, shared_sd, runs)).astype(int) if shared_sd > 0 else np.zeros(runs, dtype=int)
    cdf = np.cumsum(book.pmf, axis=1)
    cdf /= cdf[:, -1:]
    n_days = len(grid.days)
    total = np.zeros(runs * weeks)
    run_base = np.arange(runs)[None, :] * weeks
    for start in range(0, n, chunk):
        rows = slice(start, min(start + chunk, n))
        m = rows.stop - rows.start
        u, slipped = rng.random((m, runs)), rng.random((m, runs)) < slip[0]
        pick = np.empty((m, runs), dtype=np.int64)
        for r in range(m):
            pick[r] = np.searchsorted(cdf[rows.start + r], u[r], side="right")
        never = pick >= n_days
        offset = (book.due_off[rows, None] + grid.days[np.minimum(pick, n_days - 1)] + shift[rows, None]
                  + shared[None, :] + slipped * int(slip[1]))
        week = np.maximum(offset // 7, 0)
        keep = ~never & (week < weeks)
        amounts = np.broadcast_to(book.amount[rows, None], (m, runs))
        total += np.bincount((run_base + week)[keep], weights=amounts[keep], minlength=runs * weeks)
    return total.reshape(runs, weeks)


def first_below(values: np.ndarray, floor: float):
    """1-based week number of the first value below the floor, or None."""
    hits = np.flatnonzero(np.asarray(values) < floor)
    return int(hits[0]) + 1 if len(hits) else None


# ------------------------------------------------------------------ customer behaviour table
def behaviour_table(hist: pd.DataFrame, model: Behaviour, book: Book, exp: np.ndarray, weeks: int,
                    as_of: pd.Timestamp, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    b, grid = cfg["behaviour"], model.grid
    h = hist.assign(late=(hist.paid_date - hist.due_date).dt.days,
                    elapsed=(as_of - hist.due_date).dt.days)
    h["status"] = np.select([h.paid_date.notna() & (h.late < grid.horizon), h.paid_date.notna() | (h.elapsed >= grid.horizon)],
                            ["paid", "never"], "open")
    recent_from = as_of - days(int(b["recent_days"]))
    open_meta = book.meta.assign(exp13=exp[:, :weeks].sum(axis=1))
    open_only = open_meta[open_meta.source == OPEN]
    last_paid = h.groupby("customer").paid_date.max()
    rows = []
    for customer in sorted(set(h.customer) | set(open_only.customer)):
        ch = h[h.customer == customer]
        paid = ch[ch.status == "paid"]
        pmf = model.daily_pmf(customer)
        p_due = pmf[:-1][grid.days <= 0].sum()
        p_30 = pmf[:-1][grid.days <= 30].sum()
        never = pmf[-1]
        mean_late = float((pmf[:-1] * grid.days).sum() / max(1 - never, 1e-9))
        recent = paid[paid.due_date >= recent_from].late
        earlier = paid[paid.due_date < recent_from].late
        trend = recent.median() - earlier.median() if len(recent) >= 3 and len(earlier) >= 3 else np.nan
        own = model.own_invoices.get(customer, 0.0)
        co = open_only[open_only.customer == customer]
        overdue_90 = co[co.days_overdue > 90].amount.sum()
        if overdue_90 > 0 and (pd.isna(last_paid.get(customer)) or last_paid.get(customer) < as_of - days(90)):
            flag = "No payment in 90 days, invoices over 90 days overdue: possible bad debt"
        elif not np.isnan(trend) and trend >= b["trend_alert_days"]:
            flag = f"Paying {trend:.0f} days later than before"
        elif own / (own + model.k) < 0.5:
            flag = "Little history: mostly the segment pattern"
        else:
            flag = ""
        rows.append({
            "customer": customer, "segment": model.segment_of.get(customer) or "Unassigned",
            "invoices_in_history": len(ch), "paid": len(paid), "never_paid": int((ch.status == "never").sum()),
            "still_open": int((ch.status == "open").sum()),
            "observed_median_days_late": paid.late.median(),
            "observed_share_paid_by_due_date": (paid.late <= 0).mean() if len(paid) else np.nan,
            "observed_bad_debt_share": (ch.status == "never").sum() / max(((ch.status != "open").sum()), 1)
            if (ch.status != "open").any() else np.nan,
            "weight_on_own_history": own / (own + model.k),
            "chance_paid_by_due_date": p_due, "chance_paid_within_30_days_late": p_30,
            "chance_never_paid": never, "expected_days_late_if_paid": mean_late,
            "recent_change_in_median_days_late": trend,
            "open_amount_rs": co.amount.sum(), "overdue_amount_rs": co[co.days_overdue > 0].amount.sum(),
            "expected_receipts_13_weeks_rs": co.exp13.sum(), "flag": flag,
        })
    table = pd.DataFrame(rows).sort_values("open_amount_rs", ascending=False).set_index("customer")

    seg_rows = []
    for label, haz in list(model.segment_h.items()) + [("All customers", model.overall)]:
        part = h if label == "All customers" else h[h.customer.map(lambda c: model.segment_of.get(c) == label)]
        paid = part[part.status == "paid"]
        resolved = (part.status != "open").sum()
        pmf = daily_pmf(haz, grid)
        seg_rows.append({"segment": label, "customers": part.customer.nunique(), "invoices": len(part),
                         "observed_median_days_late": paid.late.median(),
                         "observed_share_paid_by_due_date": (paid.late <= 0).mean(),
                         "observed_bad_debt_share": (part.status == "never").sum() / max(resolved, 1),
                         "chance_paid_by_due_date": pmf[:-1][grid.days <= 0].sum(),
                         "chance_paid_within_30_days_late": pmf[:-1][grid.days <= 30].sum(),
                         "chance_never_paid": pmf[-1]})
    return table, pd.DataFrame(seg_rows).set_index("segment")


# ------------------------------------------------------------------ backtest
def backtest(hist: pd.DataFrame, segment_of: dict, as_of: pd.Timestamp, cfg: dict, issues: list) -> dict | None:
    bt, weeks = cfg["backtest"], int(cfg["forecast"]["weeks"])
    horizon = int(cfg["behaviour"]["bad_debt_days"])
    last = as_of - days(7 * weeks)
    cuts = [last - days(7 * int(bt["spacing_weeks"]) * j) for j in range(int(bt["forecast_dates"]))][::-1]
    earliest_ok = hist.invoice_date.min() + days(7 * int(bt["min_history_weeks"]))
    for cut in [c for c in cuts if c < earliest_ok]:
        issue(issues, "backtest", f"{cut:%d %b %Y}", "Less history than backtest.min_history_weeks before this date",
              "Forecast date skipped")
    cuts = [c for c in cuts if c >= earliest_ok]
    if not cuts:
        return None
    weekly, per_customer, coverage = [], [], []
    for cut in cuts:
        known = hist[hist.invoice_date < cut]
        blind = known.assign(paid_date=known.paid_date.where(known.paid_date < cut))
        model = fit_behaviour(blind, segment_of, cut, cfg)
        open_then = known[known.paid_date.isna() | (known.paid_date >= cut)]
        book = build_book(open_then, model, cut)
        exp = expected_receipts(book, weeks)
        dd = due_date_receipts(book, weeks, horizon)
        paid_week = ((open_then.paid_date - cut).dt.days // 7).to_numpy()
        actual_inv = np.zeros((len(open_then), weeks))
        hit = ~np.isnan(paid_week) & (paid_week < weeks)
        actual_inv[np.flatnonzero(hit), paid_week[hit].astype(int)] = open_then.amount.to_numpy()[hit]
        sims = simulate(book, weeks, int(bt["runs"]), int(cfg["simulation"]["seed"]),
                        float(cfg["simulation"]["shared_delay_sd_days"]))
        cum = np.cumsum(sims, axis=1)
        p10, p90 = np.percentile(cum, 10, axis=0), np.percentile(cum, 90, axis=0)
        actual = actual_inv.sum(axis=0)
        for w in range(weeks):
            weekly.append({"forecast_date": cut, "week": w + 1, "actual_rs": actual[w],
                           "due_date_method_rs": dd[:, w].sum(), "behaviour_method_rs": exp[:, w].sum(),
                           "actual_cumulative_rs": actual[:w + 1].sum(),
                           "due_date_method_cumulative_rs": dd[:, :w + 1].sum(),
                           "behaviour_method_cumulative_rs": exp[:, :w + 1].sum(),
                           "behaviour_p10_cumulative_rs": p10[w], "behaviour_p90_cumulative_rs": p90[w]})
            coverage.append(p10[w] <= actual[:w + 1].sum() <= p90[w])
        per_customer.append(pd.DataFrame({"forecast_date": cut, "customer": book.meta.customer,
                                          "segment": book.meta.segment, "actual_rs": actual_inv.sum(axis=1),
                                          "due_date_method_rs": dd[:, :weeks].sum(axis=1),
                                          "behaviour_method_rs": exp[:, :weeks].sum(axis=1)}))
    weekly = pd.DataFrame(weekly)
    weekly["due_date_method_error_rs"] = weekly.due_date_method_rs - weekly.actual_rs
    weekly["behaviour_method_error_rs"] = weekly.behaviour_method_rs - weekly.actual_rs
    by_cut = weekly.groupby("forecast_date").agg(
        actual_rs=("actual_rs", "sum"), due_date_method_rs=("due_date_method_rs", "sum"),
        behaviour_method_rs=("behaviour_method_rs", "sum"),
        due_wape=("due_date_method_error_rs", lambda e: e.abs().sum()),
        beh_wape=("behaviour_method_error_rs", lambda e: e.abs().sum()))
    by_cut["due_date_method_total_error_pct"] = by_cut.due_date_method_rs / by_cut.actual_rs - 1
    by_cut["behaviour_method_total_error_pct"] = by_cut.behaviour_method_rs / by_cut.actual_rs - 1
    by_cut["due_date_method_weekly_error_pct"] = by_cut.pop("due_wape") / by_cut.actual_rs
    by_cut["behaviour_method_weekly_error_pct"] = by_cut.pop("beh_wape") / by_cut.actual_rs
    for method in ("due_date_method", "behaviour_method"):      # how far off the running total was, on average
        gap = (weekly[f"{method}_cumulative_rs"] - weekly.actual_cumulative_rs).abs().groupby(weekly.forecast_date).mean()
        by_cut[f"{method}_cumulative_error_pct"] = gap / by_cut.actual_rs
    last_week = weekly[weekly.week == weeks].set_index("forecast_date")
    by_cut["actual_inside_p10_p90"] = ((last_week.behaviour_p10_cumulative_rs <= last_week.actual_cumulative_rs)
                                       & (last_week.actual_cumulative_rs <= last_week.behaviour_p90_cumulative_rs))
    by_cut["actual_inside_p10_p90"] = by_cut.actual_inside_p10_p90.map({True: "yes", False: "no"})

    cust = pd.concat(per_customer)
    seg = cust.groupby("segment")[["actual_rs", "due_date_method_rs", "behaviour_method_rs"]].sum()
    seg["due_date_method_error_pct"] = seg.due_date_method_rs / seg.actual_rs - 1
    seg["behaviour_method_error_pct"] = seg.behaviour_method_rs / seg.actual_rs - 1
    misses = cust.groupby(["customer", "segment"])[["actual_rs", "due_date_method_rs", "behaviour_method_rs"]].sum()
    misses["behaviour_method_error_rs"] = misses.behaviour_method_rs - misses.actual_rs
    misses = misses.reindex(misses.behaviour_method_error_rs.abs().sort_values(ascending=False).index).head(12)
    misses = misses.reset_index().set_index("customer")

    total_actual = by_cut.actual_rs.sum()
    summary = {
        "dates": cuts,
        "due_total_abs": float(by_cut.due_date_method_total_error_pct.abs().mean()),
        "beh_total_abs": float(by_cut.behaviour_method_total_error_pct.abs().mean()),
        "due_bias": float(by_cut.due_date_method_rs.sum() / total_actual - 1),
        "beh_bias": float(by_cut.behaviour_method_rs.sum() / total_actual - 1),
        "due_weekly": float(weekly.due_date_method_error_rs.abs().sum() / total_actual),
        "beh_weekly": float(weekly.behaviour_method_error_rs.abs().sum() / total_actual),
        "due_cumulative": float(by_cut.due_date_method_cumulative_error_pct.mean()),
        "beh_cumulative": float(by_cut.behaviour_method_cumulative_error_pct.mean()),
        "coverage_weeks": float(np.mean(coverage)),
        "coverage_totals": int((by_cut.actual_inside_p10_p90 == "yes").sum()),
        "beh_wins": int((by_cut.behaviour_method_total_error_pct.abs()
                         < by_cut.due_date_method_total_error_pct.abs()).sum()),
    }
    return {"weekly": weekly, "by_cut": by_cut, "by_segment": seg, "misses": misses, "summary": summary}


# ------------------------------------------------------------------ scenarios
def resolve_scenario(spec: dict, book: Book, weeks: int, as_of: pd.Timestamp) -> dict:
    """Turn one scenario from the config or command line into shifts, slips and extra payments."""
    n = len(book.amount)
    shift, extra = np.zeros(n, dtype=int), np.zeros(weeks)
    notes = []
    who = spec.get("delay_customer")
    if who:
        if str(who).lower() == "largest":
            opened = book.meta[book.meta.source == OPEN]
            who = opened.groupby("customer").amount.sum().idxmax()
        if who not in set(book.meta.customer):
            raise InputError(f"Scenario '{spec.get('name')}': customer '{who}' has no open invoices or billing")
        d = int(spec.get("delay_days", 30))
        shift[(book.meta.customer == who).to_numpy()] = d
        notes.append(f"{who} pays {d} days later than usual")
    share = float(spec.get("slip_pct", 0)) / 100
    slip_days = int(spec.get("slip_days", 14))
    if share > 0:
        notes.append(f"{share:.0%} of receipts arrive {slip_days} days late")
    if spec.get("extra_outflow"):
        amount = float(parse_amounts(pd.Series([spec["extra_outflow"]])).iloc[0])
        when = pd.to_datetime(str(spec.get("extra_outflow_date", as_of.date())), errors="coerce")
        if pd.isna(when):
            raise InputError(f"Scenario '{spec.get('name')}': extra_outflow_date is not a date")
        week = (when - as_of).days // 7
        if not 0 <= week < weeks:
            raise InputError(f"Scenario '{spec.get('name')}': extra outflow date {when:%d %b %Y} is outside the forecast")
        extra[week] += amount
        notes.append(f"extra payment of Rs {amount:,.0f} on {when:%d %b %Y}")
    return {"name": spec.get("name") or "; ".join(notes), "description": "; ".join(notes) or "As forecast",
            "shift": shift, "slip": (share, slip_days), "extra": extra}


# ------------------------------------------------------------------ charts
def tidy(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GREY)
    ax.tick_params(colors=GREY, labelsize=10)


def week_labels(forecast: pd.DataFrame) -> list[str]:
    return ["Today"] + [f"W{w}\n{d:%d %b}" for w, d in zip(forecast.index, forecast.week_ending)]


def chart_fan(forecast: pd.DataFrame, opening: float, buffer: float, path: Path) -> None:
    x = np.arange(len(forecast) + 1)
    series = {c: np.concatenate([[opening], forecast[c].to_numpy()]) / CRORE
              for c in ("closing_p10_rs", "closing_p50_rs", "closing_p90_rs", "due_date_method_closing_rs")}
    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.fill_between(x, series["closing_p10_rs"], series["closing_p90_rs"], color=BLUE, alpha=0.6, lw=0,
                    label="P10 to P90 (8 in 10 simulated outcomes)")
    ax.plot(x, series["closing_p50_rs"], color=NAVY, lw=2.4, marker="o", ms=4, label="P50 (median), customer behaviour")
    ax.plot(x, series["due_date_method_closing_rs"], color=AMBER, lw=2, ls="--",
            label="Due-date method (everyone pays on time)")
    ax.axhline(buffer / CRORE, color=GREY, lw=1.2, ls=":")
    ax.text(x[-1], buffer / CRORE, f"Minimum buffer Rs {buffer / CRORE:.1f} crore", color=GREY, fontsize=9,
            ha="right", va="bottom")
    p50_week, p10_week = first_below(forecast.closing_p50_rs, buffer), first_below(forecast.closing_p10_rs, buffer)
    due_week = first_below(forecast.due_date_method_closing_rs, buffer)
    if p10_week:
        ax.annotate(f"P10 below buffer\nin week {p10_week}", (p10_week, series["closing_p10_rs"][p10_week]),
                    xytext=(0, -38), textcoords="offset points", ha="center", fontsize=9, color=NAVY,
                    arrowprops=dict(arrowstyle="->", color=NAVY))
    ax.set_xticks(x, week_labels(forecast), fontsize=8.5)
    ax.set_ylabel("Closing bank balance (Rs crore)", color=GREY)
    ax.set_ylim(min(0, series["closing_p10_rs"].min() * 1.15), None)
    tidy(ax)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    if p50_week and not due_week:
        title = (f"Due-date method never breaks the buffer; customer behaviour puts the median below it "
                 f"in week {p50_week}")
    elif p10_week and not due_week:
        chance = forecast.chance_below_buffer.loc[p10_week]
        title = (f"Due-date method: never below the buffer. Customer behaviour: a {chance:.0%} "
                 f"chance of breaking it in week {p10_week}")
    else:
        title = (f"Median closing balance bottoms at Rs {series['closing_p50_rs'][1:].min():.2f} crore "
                 f"in week {int(np.argmin(series['closing_p50_rs'][1:])) + 1}")
    ax.set_title(title, fontsize=12, color=NAVY, loc="left", pad=12)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def chart_backtest(bt: dict, path: Path) -> None:
    by_cut, weekly, s = bt["by_cut"], bt["weekly"], bt["summary"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 5.6), gridspec_kw={"width_ratios": [1, 1.2]})
    cut = by_cut.index[-1]
    one = weekly[weekly.forecast_date == cut]
    w = one.week.to_numpy()
    left.fill_between(w, one.behaviour_p10_cumulative_rs / CRORE, one.behaviour_p90_cumulative_rs / CRORE,
                      color=BLUE, alpha=0.6, lw=0, label="Behaviour P10 to P90")
    left.plot(w, one.actual_cumulative_rs / CRORE, color="#222222", lw=2.6, label="Actually received")
    left.plot(w, one.due_date_method_cumulative_rs / CRORE, color=AMBER, lw=2, ls="--", label="Due-date method")
    left.plot(w, one.behaviour_method_cumulative_rs / CRORE, color=NAVY, lw=2, ls=(0, (1, 1.5)),
              label="Behaviour method")
    left.set_xlabel("Week after the forecast date", color=GREY)
    left.set_ylabel("Receipts so far (Rs crore)", color=GREY)
    left.set_title(f"Running total, forecast made {cut:%d %b %Y}", fontsize=10.5, color=GREY, loc="left")
    left.legend(frameon=False, fontsize=9, loc="lower right")

    x = np.arange(len(by_cut))
    left_bars = by_cut.due_date_method_cumulative_error_pct * 100
    right_bars = by_cut.behaviour_method_cumulative_error_pct * 100
    right.bar(x - 0.2, left_bars, width=0.4, color=AMBER, label="Due-date method")
    right.bar(x + 0.2, right_bars, width=0.4, color=NAVY, label="Behaviour method")
    right.set_xticks(x, [d.strftime("%d %b\n%Y") for d in by_cut.index], fontsize=8.5)
    right.set_xlabel("Past forecast date", color=GREY)
    right.set_ylabel("Average gap in the running total (% of actual)", color=GREY)
    right.set_title("Same test at every past forecast date", fontsize=10.5, color=GREY, loc="left")
    right.legend(frameon=False, fontsize=9, loc="upper left")
    right.set_ylim(0, max(left_bars.max(), right_bars.max()) * 1.3)
    for ax in (left, right):
        tidy(ax)
    fig.suptitle(f"Backtest: on an average week the due-date method's running total of receipts was "
                 f"{s['due_cumulative']:.0%} off, the behaviour method's {s['beh_cumulative']:.0%}",
                 fontsize=12.5, color=NAVY, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def chart_behaviour(model: Behaviour, path: Path) -> None:
    grid = model.grid
    fig, ax = plt.subplots(figsize=(10, 5.4))
    colours = [NAVY, BLUE, AMBER, GREY, "#7F7F7F", "#2E75B6"]
    curves = sorted(model.segment_h.items(), key=lambda kv: -daily_pmf(kv[1], grid)[:-1][grid.days <= 0].sum())
    for (label, haz), colour in zip(curves, colours):
        pmf = daily_pmf(haz, grid)
        ax.plot(grid.days, np.cumsum(pmf[:-1]) * 100, color=colour, lw=2.2, label=label)
    overall = daily_pmf(model.overall, grid)
    cum = np.cumsum(overall[:-1])
    on_time = cum[grid.days == 0][0]
    ax.plot(grid.days, cum * 100, color="#222222", lw=1.4, ls="--", label="All customers")
    ax.axvline(0, color=GREY, lw=1, ls=":")
    ax.text(-1.5, 96, "due date", color=GREY, fontsize=9, ha="right", va="top")
    ax.set_xlim(grid.days[0], 120)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Days after the due date (negative = early)", color=GREY)
    ax.set_ylabel("Share of invoices paid (%)", color=GREY)
    tidy(ax)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    d80 = grid.days[np.argmax(cum >= 0.8)] if (cum >= 0.8).any() else None
    title = f"Only {on_time:.0%} of invoices are paid by the due date"
    if d80 is not None:
        title += f"; it takes {d80} days past due to collect 80%"
    ax.set_title(title, fontsize=12.5, color=NAVY, loc="left", pad=12)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ------------------------------------------------------------------ Excel
def pretty(name: str) -> str:
    """closing_p10_rs -> Closing P10 (Rs)."""
    text = str(name).replace("_", " ")
    for old, new in ((" rs", " (Rs)"), (" pct", " %"), ("p10", "P10"), ("p50", "P50"), ("p90", "P90")):
        text = text.replace(old, new)
    return text[0].upper() + text[1:]


PERCENT_WORDS = ("share", "chance", "_pct", "weight_on", "coverage")


def write_sheet(writer, frame: pd.DataFrame, sheet: str, start_row: int = 0, title: str | None = None) -> int:
    """Write one table with a styled header. Returns the next free row."""
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    data = frame.reset_index() if frame.index.name or not isinstance(frame.index, pd.RangeIndex) else frame
    if title:
        pd.DataFrame([title]).to_excel(writer, sheet_name=sheet, startrow=start_row, index=False, header=False)
        writer.sheets[sheet].cell(start_row + 1, 1).font = Font(bold=True, color="1F4E78", size=12)
        start_row += 1
    data.rename(columns=pretty).to_excel(writer, sheet_name=sheet, startrow=start_row, index=False)
    ws = writer.sheets[sheet]
    for col, name in enumerate(data.columns, start=1):
        head = ws.cell(start_row + 1, col)
        head.font, head.fill = Font(bold=True, color="FFFFFF"), PatternFill("solid", fgColor="1F4E78")
        head.alignment = Alignment(wrap_text=True, vertical="center")
        name = str(name)
        if pd.api.types.is_datetime64_any_dtype(data[name]):
            fmt = "dd-mmm-yyyy"
        elif any(word in name for word in PERCENT_WORDS):
            fmt = "0.0%"
        elif "days" in name and not name.endswith("_rs"):
            fmt = "#,##0.0"
        else:
            fmt = "#,##0"
        for row in range(start_row + 2, start_row + 2 + len(data)):
            cell = ws.cell(row, col)
            if cell.value is not None and not isinstance(cell.value, (str, bool)):
                cell.number_format = fmt
        longest = max([min(len(pretty(name)), 22)] + [len(str(v)) for v in data[name].head(200)])
        width = min(max(longest * 1.0 + 2, 11), 70 if name in ("problem", "action_taken", "flag", "description",
                                                               "suggested_action", "value") else 40)
        letter = get_column_letter(col)
        ws.column_dimensions[letter].width = max(ws.column_dimensions[letter].width or 0, width)
    if start_row <= 1:
        ws.freeze_panes = ws.cell(start_row + 2, 2)
    return start_row + len(data) + 3


# ------------------------------------------------------------------ run
def run(cfg: dict, output: Path, images: Path | None) -> dict:
    """The whole job. Returns the main tables so tests and notebooks can use them."""
    issues: list = []
    weeks = int(cfg["forecast"]["weeks"])
    horizon = int(cfg["behaviour"]["bad_debt_days"])
    segment_of = load_customers(cfg["files"].get("customers"), cfg["customer_columns"], issues)
    hist = load_history(cfg, issues)
    for name in sorted(set(hist.customer) - set(segment_of)):
        issue(issues, "payment history", name, "Customer not in the customer master",
              "No segment: pooled with the whole book")
    open_inv = load_open_invoices(cfg, issues, hist, segment_of)
    if hist.empty:
        raise InputError("The payment history has no usable rows (see the reasons above).")

    as_of = cfg["cash"].get("as_of")
    if as_of:
        as_of = pd.Timestamp(str(as_of)).normalize()
    else:
        as_of = max(hist.paid_date.max(), hist.invoice_date.max(), open_inv.invoice_date.max()) + days(1)
        issue(issues, "settings", "cash.as_of", "No as-of date set", f"Using {as_of:%d %b %Y}, the day after the latest date in the data")
    opening, buffer = float(cfg["cash"]["opening_balance"]), float(cfg["cash"]["minimum_buffer"])
    end = as_of + days(7 * weeks - 1)
    sim_cfg = cfg["simulation"]
    runs, seed, shared_sd = int(sim_cfg["runs"]), int(sim_cfg["seed"]), float(sim_cfg["shared_delay_sd_days"])

    # behaviour and the book of receipts
    fit_hist = hist[hist.invoice_date < as_of]
    model = fit_behaviour(fit_hist, segment_of, as_of, cfg)
    book = build_book(open_inv, model, as_of)
    if cfg["forecast"]["future_billing"]:
        book = join_books(book, build_book(future_billing(fit_hist, open_inv, as_of, cfg), model, as_of, BILLING))
    exp = expected_receipts(book, weeks)
    dd = due_date_receipts(book, weeks, horizon)

    # payments
    outflows = load_outflows(cfg["files"]["outflows"], as_of, end)
    out_week = ((outflows.date - as_of).dt.days // 7).to_numpy()
    payments = np.bincount(out_week, weights=outflows.amount.to_numpy(), minlength=weeks)[:weeks]
    by_category = outflows.assign(week=out_week + 1).pivot_table(index="week", columns="category", values="amount",
                                                                  aggfunc="sum", fill_value=0)

    # scenarios, base case first; the same random numbers for every scenario (a fair comparison)
    specs = [{"name": "Base case"}] + list(cfg.get("scenarios") or [])
    results = []
    for spec in specs:
        sc = resolve_scenario(spec, book, weeks, as_of)
        receipts = simulate(book, weeks, runs, seed, shared_sd, sc["shift"], sc["slip"])
        pay = payments + sc["extra"]
        closing = opening + np.cumsum(receipts - pay[None, :], axis=1)
        sc_exp = expected_receipts(book, weeks, sc["shift"], sc["slip"]) if spec is not specs[0] else exp
        sc.update(receipts=receipts, payments=pay, closing=closing, exp=sc_exp,
                  p10=np.percentile(closing, 10, axis=0), p50=np.percentile(closing, 50, axis=0),
                  p90=np.percentile(closing, 90, axis=0),
                  expected_closing=opening + np.cumsum(sc_exp[:, :weeks].sum(axis=0) - pay))
        results.append(sc)
    base = results[0]

    is_open = (book.meta.source == OPEN).to_numpy()
    week_start = [as_of + days(7 * w) for w in range(weeks)]
    receipts_open, receipts_new = exp[is_open, :weeks].sum(axis=0), exp[~is_open, :weeks].sum(axis=0)
    total_receipts = receipts_open + receipts_new
    closing_exp = opening + np.cumsum(total_receipts - payments)
    dd_receipts = dd[:, :weeks].sum(axis=0)
    dd_closing = opening + np.cumsum(dd_receipts - payments)
    forecast = pd.DataFrame({
        "week": np.arange(1, weeks + 1), "week_starting": week_start, "week_ending": [d + days(6) for d in week_start],
        "opening_balance_rs": np.concatenate([[opening], closing_exp[:-1]]),
        "receipts_open_invoices_rs": receipts_open, "receipts_new_billing_rs": receipts_new,
        "total_receipts_rs": total_receipts, "payments_rs": payments, "closing_balance_rs": closing_exp,
        "closing_p10_rs": base["p10"], "closing_p50_rs": base["p50"], "closing_p90_rs": base["p90"],
        "minimum_buffer_rs": buffer, "chance_below_buffer": (base["closing"] < buffer).mean(axis=0),
        "due_date_method_receipts_rs": dd_receipts, "due_date_method_closing_rs": dd_closing,
    }).set_index("week")
    p50_week, p10_week = first_below(base["p50"], buffer), first_below(base["p10"], buffer)
    dd_week = first_below(dd_closing, buffer)
    forecast["flag"] = ["P50 below buffer" if p50 < buffer else ("P10 below buffer" if p10 < buffer else "")
                        for p10, p50 in zip(base["p10"], base["p50"])]

    # collections priority for the first week that P10 breaks the buffer (else the lowest P10 week)
    target = p10_week or int(np.argmin(base["p10"])) + 1
    through = exp[:, :target].sum(axis=1)
    col = book.meta.assign(expected_by_target_week_rs=through, expected_in_target_week_rs=exp[:, target - 1],
                           chance_received_by_target_week=through / book.amount,
                           amount_at_risk_rs=book.amount - through)
    col = col[is_open].copy()
    terms_late = {c: model.daily_pmf(c) for c in col.customer.unique()}
    col["customer_expected_days_late"] = [float((terms_late[c][:-1] * model.grid.days).sum() / max(1 - terms_late[c][-1], 1e-9))
                                          for c in col.customer]
    sort_key = "amount_at_risk_rs" if str(cfg["collections"]["sort_by"]).lower().startswith("at") else "expected_by_target_week_rs"
    col = col.sort_values(sort_key, ascending=False).head(int(cfg["collections"]["top_n"]))
    col["suggested_action"] = [
        f"{d} days overdue: call {c}'s accounts team and agree a payment date" if d > 0 else
        f"Due {due:%d %b}: confirm it is in {c}'s payment run" for d, c, due in zip(col.days_overdue, col.customer, col.due_date)]
    col.insert(0, "rank", np.arange(1, len(col) + 1))
    collections = col[["rank", "invoice", "customer", "segment", "amount", "invoice_date", "due_date", "days_overdue",
                       "customer_expected_days_late", "expected_in_target_week_rs", "expected_by_target_week_rs",
                       "chance_received_by_target_week", "amount_at_risk_rs", "suggested_action"]].rename(
        columns={"amount": "amount_rs"}).set_index("rank")

    customers, segments = behaviour_table(fit_hist, model, book, exp, weeks, as_of, cfg)
    bt = backtest(fit_hist, segment_of, as_of, cfg, issues) if cfg["backtest"]["enabled"] else None

    scen_rows, scen_weekly = [], {}
    for sc in results:
        scen_rows.append({"scenario": sc["name"], "what_changes": sc["description"],
                          "expected_receipts_13_weeks_rs": sc["exp"][:, :weeks].sum(),
                          "extra_payments_rs": sc["extra"].sum(),
                          "lowest_p50_rs": sc["p50"].min(), "week_of_lowest_p50": int(np.argmin(sc["p50"])) + 1,
                          "lowest_p10_rs": sc["p10"].min(), "week_of_lowest_p10": int(np.argmin(sc["p10"])) + 1,
                          "first_week_p50_below_buffer": first_below(sc["p50"], buffer) or "none",
                          "first_week_p10_below_buffer": first_below(sc["p10"], buffer) or "none",
                          "closing_p50_week_13_rs": sc["p50"][-1]})
        scen_weekly[f"{sc['name']}: P50"] = sc["p50"]
        scen_weekly[f"{sc['name']}: P10"] = sc["p10"]
    scenarios = pd.DataFrame(scen_rows).set_index("scenario")
    scen_weekly = pd.DataFrame(scen_weekly, index=pd.Index(np.arange(1, weeks + 1), name="week"))
    issues = pd.DataFrame(issues, columns=["source", "row", "problem", "action_taken"])

    # ---------------- workbook
    workbook = output / "cash_forecast.xlsx"
    output.mkdir(parents=True, exist_ok=True)
    summary_rows = [
        ("As-of date (week 1 starts)", f"{as_of:%a %d %b %Y}"),
        ("Opening bank balance (Rs)", opening), ("Minimum cash buffer (Rs)", buffer),
        ("Open invoices forecast", int(is_open.sum())), ("Open receivables (Rs)", float(book.amount[is_open].sum())),
        ("Expected receipts in 13 weeks, open invoices (Rs)", float(receipts_open.sum())),
        ("Expected receipts in 13 weeks, new billing (Rs)", float(receipts_new.sum())),
        ("Scheduled payments in 13 weeks (Rs)", float(payments.sum())),
        ("Lowest P50 closing balance (Rs)", float(base["p50"].min())),
        ("Lowest P10 closing balance (Rs)", float(base["p10"].min())),
        ("First week P50 below buffer", p50_week or "none"), ("First week P10 below buffer", p10_week or "none"),
        ("First week below buffer, due-date method", dd_week or "none"),
        ("Simulation runs (seed)", f"{runs:,} ({seed})"), ("Input problems reported", len(issues)),
    ]
    if bt:
        s = bt["summary"]
        summary_rows += [("Backtest: due-date method, average 13-week total error", f"{s['due_total_abs']:.1%}"),
                         ("Backtest: behaviour method, average 13-week total error", f"{s['beh_total_abs']:.1%}")]
    overview = pd.DataFrame(summary_rows, columns=["measure", "value"]).set_index("measure")
    with pd.ExcelWriter(workbook, engine="openpyxl") as writer:
        write_sheet(writer, overview, "Summary")
        row = write_sheet(writer, forecast, "13-Week Forecast", 0,
                          f"13-week cash forecast from {as_of:%d %b %Y}: expected values, P10/P50/P90 from "
                          f"{runs:,} simulated runs, and the due-date method for comparison")
        write_sheet(writer, by_category.rename(columns=lambda c: f"{c}_rs"), "13-Week Forecast", row,
                    "Scheduled payments by week and category (Rs)")
        row = write_sheet(writer, segments, "Customer Behaviour", 0,
                          "By segment (observed history, and the pooled pattern used for forecasting)")
        write_sheet(writer, customers, "Customer Behaviour", row,
                    "By customer (largest open receivables first). Weight on own history = invoices / (invoices + "
                    f"{model.k:g})")
        write_sheet(writer, collections, "Collections Priority", 0,
                    f"Invoices that matter most for week {target} (ending {as_of + days(7 * target - 1):%d %b %Y}), "
                    + ("biggest amount still at risk first" if sort_key == "amount_at_risk_rs"
                       else "biggest expected receipts by then first"))
        if bt:
            row = write_sheet(writer, bt["by_cut"], "Backtest", 0,
                              "Each past forecast date: 13-week receipts from invoices open on that date")
            row = write_sheet(writer, bt["by_segment"], "Backtest", row, "All forecast dates together, by segment")
            row = write_sheet(writer, bt["misses"], "Backtest", row, "Largest misses of the behaviour method, by customer")
            write_sheet(writer, bt["weekly"].set_index("forecast_date"), "Backtest", row, "Week by week")
        row = write_sheet(writer, scenarios, "Scenarios", 0, f"Scenarios (minimum buffer Rs {buffer:,.0f})")
        write_sheet(writer, scen_weekly, "Scenarios", row, "Closing balance by week (Rs)")
        write_sheet(writer, outflows.rename(columns={"amount": "amount_rs"}).set_index("date"), "Outflow Schedule")
        write_sheet(writer, issues if len(issues) else pd.DataFrame({"problem": ["No input problems found"]}),
                    "Data Issues")
        for ws in writer.book.worksheets:
            ws.sheet_view.showGridLines = False
    if images is not None:
        images.mkdir(parents=True, exist_ok=True)
        chart_fan(forecast, opening, buffer, images / "cash_fan_chart.png")
        chart_behaviour(model, images / "payment_behaviour.png")
        if bt:
            chart_backtest(bt, images / "backtest.png")

    # ---------------- console
    overall = daily_pmf(model.overall, model.grid)
    print(f"As-of date          {as_of:%a %d %b %Y}; forecast to {end:%d %b %Y} ({weeks} weeks)")
    print(f"History             {len(hist):,} invoices due {hist.due_date.min():%d %b %Y} to {hist.due_date.max():%d %b %Y}, "
          f"{hist.customer.nunique()} customers")
    left_out = int(issues.action_taken.str.contains("left out", case=False).sum()) if len(issues) else 0
    print(f"Input problems      {len(issues)} reported (sheet 'Data Issues'), {left_out} rows left out")
    overdue = book.amount[is_open & (book.due_off < 0)].sum()
    print(f"Open receivables    {int(is_open.sum())} invoices, {crore(book.amount[is_open].sum())} "
          f"({crore(overdue)} already overdue)")
    print(f"Payment behaviour   all customers: paid by due date {overall[:-1][model.grid.days <= 0].sum():.0%}, "
          f"within 30 days late {overall[:-1][model.grid.days <= 30].sum():.0%}, "
          f"never paid within {horizon} days {overall[-1]:.1%}")
    print(f"Little history      {int((customers.weight_on_own_history < 0.5).sum())} customers lean mostly on their "
          f"segment (weight on own history below 50%)")
    print(f"\n{'Week':<6}{'Ending':<9}{'Receipts':>13}{'Payments':>13}{'Closing':>14}{'P10':>14}{'P50':>14}"
          f"{'P90':>14}{'Due-date':>14}")
    for w, r in forecast.iterrows():
        print(f"{w:<6}{r.week_ending:%d %b}  {r.total_receipts_rs:>13,.0f}{r.payments_rs:>13,.0f}"
              f"{r.closing_balance_rs:>14,.0f}{r.closing_p10_rs:>14,.0f}{r.closing_p50_rs:>14,.0f}"
              f"{r.closing_p90_rs:>14,.0f}{r.due_date_method_closing_rs:>14,.0f}")
    print(f"\nBuffer {crore(buffer)}: P50 first below in week {p50_week or 'none'}, P10 first below in week "
          f"{p10_week or 'none'}, due-date method {'week ' + str(dd_week) if dd_week else 'never'}")
    print(f"Collections list    top {len(collections)} invoices for week {target}: Rs "
          f"{collections.expected_by_target_week_rs.sum():,.0f} expected by then, Rs "
          f"{collections.amount_at_risk_rs.sum():,.0f} at risk")
    if bt:
        s = bt["summary"]
        print(f"\nBacktest            {len(s['dates'])} forecast dates, {s['dates'][0]:%d %b %Y} to {s['dates'][-1]:%d %b %Y}, "
              f"13 weeks of receipts from the invoices open on each date")
        print(f"{'':42}{'Due-date':>12}{'Behaviour':>12}")
        print(f"{'Average error in the 13-week total':<42}{s['due_total_abs']:>12.1%}{s['beh_total_abs']:>12.1%}")
        print(f"{'Overall bias (forecast / actual - 1)':<42}{s['due_bias']:>+12.1%}{s['beh_bias']:>+12.1%}")
        print(f"{'Weekly error (sum of |error| / actual)':<42}{s['due_weekly']:>12.1%}{s['beh_weekly']:>12.1%}")
        print(f"{'Running-total error (average week)':<42}{s['due_cumulative']:>12.1%}{s['beh_cumulative']:>12.1%}")
        print(f"Behaviour method closer on the 13-week total at {s['beh_wins']} of {len(s['dates'])} dates; actual "
              f"inside its P10-P90 band in {s['coverage_weeks']:.0%} of weeks (cumulative), "
              f"{s['coverage_totals']} of {len(s['dates'])} 13-week totals")
    print(f"\n{'Scenario':<44}{'Lowest P50':>14}{'Lowest P10':>14}{'P50 < buffer':>14}{'P10 < buffer':>14}")
    for name, r in scenarios.iterrows():
        print(f"{name[:43]:<44}{r.lowest_p50_rs:>14,.0f}{r.lowest_p10_rs:>14,.0f}"
              f"{str(r.first_week_p50_below_buffer):>14}{str(r.first_week_p10_below_buffer):>14}")
    print(f"\nWorkbook            {workbook}")
    if images is not None:
        print(f"Charts              {images}")
    return {"as_of": as_of, "history": hist, "open_invoices": open_inv, "model": model, "book": book,
            "expected": exp, "forecast": forecast, "outflows": outflows, "customers": customers,
            "segments": segments, "collections": collections, "backtest": bt, "scenarios": scenarios,
            "issues": issues, "workbook": workbook}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="13-week cash forecast with receipts from each customer's real "
                                                 "payment behaviour, a backtest and scenarios.")
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml", help="YAML settings file")
    parser.add_argument("--open-invoices", help="open receivables CSV (overrides the config)")
    parser.add_argument("--history", help="payment history CSV (overrides the config)")
    parser.add_argument("--customers", help="customer master CSV with segments (overrides the config)")
    parser.add_argument("--outflows", help="scheduled payments YAML (overrides the config)")
    parser.add_argument("--as-of", help="forecast date, YYYY-MM-DD (week 1 starts on it)")
    parser.add_argument("--opening-balance", type=float, help="bank balance at the start of the as-of date (Rs)")
    parser.add_argument("--buffer", type=float, help="minimum cash buffer (Rs)")
    parser.add_argument("--weeks", type=int, help="forecast length in weeks")
    parser.add_argument("--runs", type=int, help="Monte Carlo runs")
    parser.add_argument("--seed", type=int, help="random seed for the simulation")
    parser.add_argument("--delay-customer", help="scenario: this customer ('largest' = largest open receivables) pays later")
    parser.add_argument("--delay-days", type=int, default=30, help="scenario: days later for --delay-customer")
    parser.add_argument("--slip-pct", type=float, help="scenario: percentage of receipts that slip")
    parser.add_argument("--slip-days", type=int, default=14, help="scenario: days the slipped receipts are late")
    parser.add_argument("--extra-outflow", type=float, help="scenario: an extra payment (Rs)")
    parser.add_argument("--extra-outflow-date", help="scenario: date of the extra payment, YYYY-MM-DD")
    parser.add_argument("--no-backtest", action="store_true", help="skip the backtest")
    parser.add_argument("--output", type=Path, default=HERE / "output", help="folder for the Excel workbook")
    parser.add_argument("--images", type=Path, default=HERE / "images", help="folder for the PNG charts")
    parser.add_argument("--no-charts", action="store_true", help="skip the PNG charts")
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config)
        for name in ("open_invoices", "history", "customers", "outflows"):
            if getattr(args, name):
                cfg["files"][name] = str(Path(getattr(args, name)).resolve())
        for arg, (section, key) in {"as_of": ("cash", "as_of"), "opening_balance": ("cash", "opening_balance"),
                                    "buffer": ("cash", "minimum_buffer"), "weeks": ("forecast", "weeks"),
                                    "runs": ("simulation", "runs"), "seed": ("simulation", "seed")}.items():
            if getattr(args, arg) is not None:
                cfg[section][key] = getattr(args, arg)
        if args.no_backtest:
            cfg["backtest"]["enabled"] = False
        custom = {}
        if args.delay_customer:
            custom.update(delay_customer=args.delay_customer, delay_days=args.delay_days)
        if args.slip_pct:
            custom.update(slip_pct=args.slip_pct, slip_days=args.slip_days)
        if args.extra_outflow:
            custom.update(extra_outflow=args.extra_outflow, extra_outflow_date=args.extra_outflow_date or cfg["cash"]["as_of"])
        if custom:
            cfg["scenarios"] = list(cfg.get("scenarios") or []) + [{"name": "Command line scenario", **custom}]
        run(cfg, args.output, None if args.no_charts else args.images)
    except InputError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
