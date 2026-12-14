"""Create the sample data for the 13-Week Cash Flow Forecaster (fixed seed, so it is repeatable).

The made-up company is Narmada Precision Castings Pvt Ltd, a Pune maker of machined castings
that sells on credit to about 120 business customers. The forecast date is Monday 14 Dec 2026.
Five files are written to data/:

    customers.csv         customer master: segment, credit terms, city, accounts e-mail
    payment_history.csv   every invoice raised in the last two years (16 Dec 2024 to 13 Dec 2026)
                          with its paid date, blank if not paid by 13 Dec 2026
    open_invoices.csv     the receivables ledger on 14 Dec 2026 (the unpaid invoices)
    outflows.yaml         scheduled payments: payroll, rent, suppliers, loan EMI, GST, TDS,
                          advance tax and one-off items, as dates or recurrence rules

A sixth file, planted_patterns.csv, records the payment habit each customer was given. The
forecaster never reads it; it is only there so the results can be checked against the truth.

Patterns planted on purpose
    segments      OEM / large corporate (60-day terms, pay close to the due date),
                  mid-size manufacturer (45 days, about two weeks late),
                  dealer / distributor (30 days, three to four weeks late, some never pay),
                  government / PSU (30 days, six to seven weeks late, paid in fortnightly
                  batches, with a rush to clear bills before the 31 March year end)
    prompt        6 OEM customers pay a few days BEFORE the due date
    largest       one OEM customer (Ashoka Motors Ltd) is about 12% of billing
    deteriorating 9 customers pay about 30 days later than before on invoices due from 1 Jul 2026,
                  and a few of those invoices are never paid
    bad debt      5 dealers stop paying altogether at a date in 2025-26; they are billed for a
                  few more weeks and then put on credit hold
    occasional    every invoice has a small chance of never being paid (highest for dealers)
    new           7 customers have their first invoice in the last ten weeks, so the history
                  says little about them (this is where pooling with the segment matters)
    write-off     unpaid invoices more than a year past due were written off, so they are in
                  the history but not in the open receivables

Input problems planted on purpose (the forecaster must report them, not hide them)
    payment_history.csv  one duplicated invoice row, one invoice paid before it was raised,
                         one credit note (negative amount), one impossible due date (30 Feb),
                         one row with no customer
    open_invoices.csv    one duplicated invoice row, one credit note, one invoice with no due date,
                         one invoice for a customer that is not in the customer master

Usage:
    python make_sample_data.py

Author : Swaminathan Narayanan
Repo   : https://github.com/Swami529796/cash-flow-forecaster
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
DATA = HERE / "data"
SEED = 20261214
AS_OF = pd.Timestamp("2026-12-14")          # the forecast date (a Monday)
FIRST_DAY = pd.Timestamp("2024-12-16")      # two years of invoices before it
DETERIORATE_FROM = pd.Timestamp("2026-07-01")


def days(n) -> np.timedelta64:
    """A whole number of days (np.timedelta64 avoids a pandas 2.2 + NumPy 2.5 deprecation warning)."""
    return np.timedelta64(int(n), "D")

# segment: terms (days), mean days late, spread of customer means, spread within a customer,
#          chance an invoice is never paid, invoices a month (low, high), median invoice (Rs)
SEGMENTS = {
    "OEM / large corporate":  dict(n=22, terms=60, late=3, between=5, within=6, never=0.002,
                                   per_month=(2.0, 4.0), size=320_000),
    "Mid-size manufacturer":  dict(n=38, terms=45, late=14, between=7, within=9, never=0.006,
                                   per_month=(1.2, 2.8), size=150_000),
    "Dealer / distributor":   dict(n=45, terms=30, late=26, between=11, within=13, never=0.02,
                                   per_month=(1.0, 2.4), size=80_000),
    "Government / PSU":       dict(n=15, terms=30, late=46, between=12, within=16, never=0.0,
                                   per_month=(0.6, 1.4), size=420_000),
}

PREFIXES = ["Shree", "Sai", "Kaveri", "Godavari", "Aravalli", "Sahyadri", "Deccan", "Konark", "Ganga",
            "Indus", "Vindhya", "Malabar", "Coromandel", "Satpura", "Narmada", "Tapti", "Krishna", "Nilgiri",
            "Konkan", "Mahanadi", "Sabari", "Chambal", "Bhima", "Tungabhadra", "Hooghly", "Brahmaputra",
            "Kalinga", "Saurashtra", "Marwar", "Awadh", "Bundel", "Chola", "Pallava", "Vijaya", "Maurya",
            "Kanchi", "Ajanta", "Ellora", "Hampi", "Sanchi", "Thar", "Lotus", "Trident", "Pinnacle", "Zenith",
            "Apex", "Unity", "Vertex", "Summit", "Orbit"]
SUFFIX = {
    "OEM / large corporate": ["Motors Ltd", "Auto Components Ltd", "Tractors Ltd", "Heavy Engineering Ltd",
                              "Pumps Ltd", "Compressors Ltd", "Power Systems Ltd"],
    "Mid-size manufacturer": ["Engineering Works Pvt Ltd", "Fabricators Pvt Ltd", "Valves Pvt Ltd",
                              "Gears Pvt Ltd", "Hydraulics Pvt Ltd", "Machine Tools Pvt Ltd", "Industries Pvt Ltd"],
    "Dealer / distributor":  ["Traders", "Agencies", "Industrial Supplies", "Distributors LLP",
                              "Sales Corporation", "Enterprises", "Hardware Mart"],
    "Government / PSU":      ["Railway Workshop", "Municipal Water Board", "Ordnance Depot", "State Transport Depot",
                              "Power Distribution Co Ltd", "Port Trust", "Irrigation Division"],
}
CITIES = ["Pune", "Mumbai", "Nashik", "Aurangabad", "Chennai", "Coimbatore", "Bengaluru", "Hyderabad",
          "Ahmedabad", "Rajkot", "Indore", "Nagpur", "Faridabad", "Ludhiana", "Jamshedpur", "Kolkata"]


def make_customers(rng: np.random.Generator) -> pd.DataFrame:
    rows, used = [], set()
    for segment, s in SEGMENTS.items():
        for _ in range(s["n"]):
            while True:
                name = f"{rng.choice(PREFIXES)} {rng.choice(SUFFIX[segment])}"
                if name not in used:
                    used.add(name)
                    break
            rows.append({"customer": name, "segment": segment})
    cust = pd.DataFrame(rows)
    cust.loc[0, "customer"] = "Ashoka Motors Ltd"                      # the largest customer
    n = len(cust)
    seg = cust.segment.map(SEGMENTS)
    cust["credit_terms_days"] = [s["terms"] for s in seg]
    cust["city"] = rng.choice(CITIES, n)
    cust["accounts_email"] = ["accounts." + "".join(ch for ch in c.lower() if ch.isalnum())[:18] + "@example.com"
                              for c in cust.customer]

    # true habits (kept in planted_patterns.csv, never read by the forecaster)
    cust["mean_late"] = [rng.normal(s["late"], s["between"]) for s in seg]
    cust["within_sd"] = [s["within"] * rng.uniform(0.7, 1.3) for s in seg]
    cust["p_never"] = [s["never"] for s in seg]
    cust["per_month"] = [rng.uniform(*s["per_month"]) for s in seg]
    cust["size"] = [s["size"] * rng.lognormal(0, 0.45) for s in seg]
    cust["pattern"] = cust.segment.map({"OEM / large corporate": "steady", "Mid-size manufacturer": "steady",
                                        "Dealer / distributor": "chronic late", "Government / PSU": "slow, batch payer"})
    cust["first_invoice"] = FIRST_DAY
    cust["stop_paying"] = pd.NaT

    oem = cust.index[cust.segment == "OEM / large corporate"]
    mid = cust.index[cust.segment == "Mid-size manufacturer"]
    dealer = cust.index[cust.segment == "Dealer / distributor"]

    cust.loc[0, ["size", "per_month", "mean_late"]] = [1_500_000, 4.0, 9.0]
    prompt = oem[1:7]
    cust.loc[prompt, "mean_late"] = rng.uniform(-6, -2, len(prompt))
    cust.loc[prompt, "within_sd"] = 3.0
    cust.loc[prompt, "pattern"] = "prompt"

    worse = list(rng.choice(mid[5:], 5, replace=False)) + list(rng.choice(dealer[10:], 4, replace=False))
    cust.loc[worse, "pattern"] = "deteriorating"

    bad = dealer[:5]
    cust.loc[bad, "pattern"] = "bad debt"
    cust.loc[bad, "stop_paying"] = [pd.Timestamp("2025-09-01") + days(int(d))
                                    for d in rng.integers(0, 330, len(bad))]

    candidates = [i for i in cust.index if i != 0 and cust.pattern[i] in ("steady", "chronic late", "slow, batch payer")]
    new = rng.choice(candidates, 7, replace=False)
    cust.loc[new, "first_invoice"] = [AS_OF - days(int(d)) for d in rng.integers(20, 70, len(new))]
    cust.loc[new, "pattern"] = "new: " + cust.loc[new, "pattern"]
    return cust


def paid_date(rng, row, invoice_date, due) -> pd.Timestamp | None:
    """Draw when one invoice is paid (None = never)."""
    late, p_never = row.mean_late, row.p_never
    if row.pattern == "deteriorating" and due >= DETERIORATE_FROM:
        late, p_never = late + 30, p_never + 0.04
    if pd.notna(row.stop_paying) and due >= row.stop_paying:
        return None
    if rng.random() < p_never:
        return None
    late_by = late + row.within_sd * rng.standard_normal()
    if row.segment == "Dealer / distributor" and rng.random() < 0.08:
        late_by += rng.exponential(30)                                       # an occasional dispute
    paid = max(due + days(round(late_by)), invoice_date + days(3))
    if row.segment == "Government / PSU":
        nxt = paid if paid.day in (1, 16) else (paid.replace(day=16) if paid.day < 16 else
                                                (paid + pd.offsets.MonthBegin(1)))
        year_end = pd.Timestamp(year=invoice_date.year + (invoice_date.month > 3), month=3, day=31)
        if nxt > year_end and invoice_date <= year_end - days(21) and rng.random() < 0.7:
            nxt = year_end - days(int(rng.integers(0, 12)))  # year-end clearing of bills
        paid = nxt
    if paid.dayofweek == 6:                                              # Sunday: banked on Monday
        paid += days(1)
    return paid


def make_invoices(rng: np.random.Generator, cust: pd.DataFrame) -> pd.DataFrame:
    rows = []
    calendar = pd.date_range(FIRST_DAY, AS_OF - days(1))
    for row in cust.itertuples():
        rate = row.per_month * 12 / 365
        hold = row.stop_paying + days(int(rng.integers(30, 80))) if pd.notna(row.stop_paying) else None
        for day in calendar:
            if day < row.first_invoice or day.dayofweek == 6 or (hold is not None and day > hold):
                continue
            for _ in range(rng.poisson(rate * 7 / 6)):
                amount = round(row.size * rng.lognormal(0, 0.5), -1)
                due = day + days(int(row.credit_terms_days))
                rows.append({"customer": row.customer, "invoice_date": day, "due_date": due, "amount_rs": amount,
                             "paid_date": paid_date(rng, row, day, due)})
    inv = pd.DataFrame(rows).sort_values(["invoice_date", "customer"]).reset_index(drop=True)
    inv.loc[inv.paid_date >= AS_OF, "paid_date"] = None                 # not known yet on the forecast date
    fy = inv.invoice_date.dt.year - (inv.invoice_date.dt.month <= 3)
    serial = inv.groupby(fy).cumcount() + 1
    inv.insert(0, "invoice_no", [f"NPC/{y % 100:02d}-{(y + 1) % 100:02d}/{s:05d}" for y, s in zip(fy, serial)])
    return inv


def plant_problems(rng, history: pd.DataFrame, open_inv: pd.DataFrame, cust: pd.DataFrame):
    h = history.copy()
    paid = h.index[h.paid_date.notna()]
    i = rng.choice(paid[:2000], 5, replace=False)
    h.loc[i[0], "paid_date"] = h.loc[i[0], "invoice_date"] - days(9)   # paid before raised
    h.loc[i[1], "amount_rs"] = -abs(h.loc[i[1], "amount_rs"])                        # credit note
    h.loc[i[2], "customer"] = ""                                                    # no customer
    h = h.astype({"due_date": object})
    h.loc[i[3], "due_date"] = "2025-02-30"                                          # impossible date
    h = pd.concat([h, h.loc[[i[4]]]]).sort_index(kind="stable")                    # duplicated row

    o = open_inv.copy().astype({"due_date": object})
    j = rng.choice(o.index[:-5], 3, replace=False)
    o.loc[j[0], "due_date"] = ""                                                    # no due date
    o = pd.concat([o, o.loc[[j[1]]]]).sort_index(kind="stable")                    # duplicated row
    credit = o.loc[[j[2]]].copy()
    credit["invoice_no"] = "NPC/CN/26-27/0042"
    credit["amount_rs"] = -round(credit.amount_rs.iloc[0] * 0.25, -1)               # credit note
    stranger = pd.DataFrame([{"invoice_no": "NPC/26-27/09001", "customer": "Hiranya Solar Projects Pvt Ltd",
                              "invoice_date": AS_OF - days(12),
                              "due_date": AS_OF + days(33), "amount_rs": 685_000.0}])
    o = pd.concat([o, credit, stranger], ignore_index=True)
    return h, o


OUTFLOWS_YAML = """\
# Scheduled payments for the 13-week cash forecast (amounts in Rs).
# rule: once (date), dates (list), weekly (weekday, every), monthly (day = 1-31 or last;
#       months = list to limit it, e.g. [3, 6, 9, 12] for quarterly).
# Optional on any rule: start, end (only use dates in this range), category,
#       weekend: previous | next (move a Saturday or Sunday date to a working day).

outflows:
  - name: Salaries
    category: Payroll
    amount: 14800000
    rule: monthly
    day: last
    weekend: previous
  - name: PF and ESI contributions
    category: Payroll
    amount: 1750000
    rule: monthly
    day: 15
    weekend: previous
  - name: Supplier payment run (raw material, consumables)
    category: Suppliers
    amount: 8200000
    rule: weekly
    weekday: friday
  - name: Factory and office rent
    category: Rent
    amount: 1350000
    rule: monthly
    day: 5
    weekend: next
  - name: Term loan EMI (machining centre)
    category: Loan EMI
    amount: 2240000
    rule: monthly
    day: 10
    weekend: next
  - name: GST payment (GSTR-3B)
    category: Taxes
    amount: 4600000
    rule: monthly
    day: 20
    weekend: previous
  - name: TDS deposit
    category: Taxes
    amount: 1100000
    rule: monthly
    day: 7
    weekend: previous
  - name: Electricity and fuel
    category: Utilities
    amount: 980000
    rule: monthly
    day: 12
    weekend: next
  - name: Advance tax instalment
    category: Taxes
    amount: 6500000
    rule: dates
    dates: [2026-12-15, 2027-03-15]
  - name: CNC machine final instalment
    category: Capital expenditure
    amount: 12500000
    rule: once
    date: 2027-01-27
  - name: Annual insurance premium
    category: Insurance
    amount: 2100000
    rule: once
    date: 2027-02-10
"""


def main() -> None:
    rng = np.random.default_rng(SEED)
    DATA.mkdir(exist_ok=True)
    cust = make_customers(rng)
    inv = make_invoices(rng, cust)

    overdue_days = (AS_OF - inv.due_date).dt.days
    open_inv = inv[inv.paid_date.isna() & (overdue_days <= 365)].drop(columns="paid_date")
    history, open_inv = plant_problems(rng, inv, open_inv, cust)

    for frame in (history, open_inv):
        for col in ("invoice_date", "due_date", "paid_date"):
            if col in frame:
                frame[col] = [v.strftime("%Y-%m-%d") if isinstance(v, pd.Timestamp) and pd.notna(v)
                              else ("" if v is None or (not isinstance(v, str) and pd.isna(v)) else v)
                              for v in frame[col]]
    history.to_csv(DATA / "payment_history.csv", index=False)
    open_inv.to_csv(DATA / "open_invoices.csv", index=False)
    cust[["customer", "segment", "credit_terms_days", "city", "accounts_email"]].to_csv(
        DATA / "customers.csv", index=False)
    planted = cust[["customer", "segment", "pattern", "mean_late", "p_never", "first_invoice", "stop_paying"]].copy()
    planted["mean_late"] = planted.mean_late.round(1)
    planted.rename(columns={"mean_late": "true_mean_days_late", "p_never": "true_chance_never_paid"}).to_csv(
        DATA / "planted_patterns.csv", index=False, date_format="%Y-%m-%d")
    (DATA / "outflows.yaml").write_text(OUTFLOWS_YAML, encoding="utf-8")

    weekly = inv.amount_rs.sum() / ((AS_OF - FIRST_DAY).days / 7)
    print(f"Customers           {len(cust)}  ({', '.join(f'{k} {v}' for k, v in cust.pattern.value_counts().items())})")
    print(f"Invoices            {len(inv):,} in the history, {len(open_inv):,} rows in the open receivables")
    print(f"Average billing     Rs {weekly:,.0f} a week")
    print(f"Open receivables    Rs {pd.to_numeric(open_inv.amount_rs).clip(lower=0).sum():,.0f}")
    print(f"Files written to    {DATA}")


if __name__ == "__main__":
    main()
