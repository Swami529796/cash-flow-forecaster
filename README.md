# 13-Week Cash Flow Forecaster (Python)

Forecasts a company's bank balance week by week for the next 13 weeks, with the receipts worked out invoice by invoice from how each customer **actually** pays, not from the due date. It adds scheduled payments, simulates 5,000 possible outcomes for a P10/P50/P90 range, tests itself against what really came in at eight past dates, runs what-if scenarios, and tells the collections team which invoices to chase first. On the sample data the usual due-date method shows Rs 6.2 crore in the bank at the end of January; the behaviour-based forecast shows Rs 2.4 crore, with a 14% chance of breaking the Rs 2 crore buffer.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=flat&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat&logo=numpy&logoColor=white)
![Excel](https://img.shields.io/badge/Excel-openpyxl-217346?style=flat&logo=microsoftexcel&logoColor=white)
![Tests](https://img.shields.io/badge/tests-8%20passing-brightgreen?style=flat)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat)

---

## The Problem

Narmada Precision Castings sells machined castings on credit to about 120 business customers: large OEMs, mid-size manufacturers, dealers and government bodies. Every Monday the finance team updates a 13-week cash forecast in a spreadsheet. The receipts line is built the simple way: **every invoice is assumed to be paid on its due date**, and anything already overdue is assumed to come in this week.

Customers do not behave like that:

- a few large OEMs pay on time or a few days early
- most mid-size customers pay about two weeks late, dealers three to four weeks late, and government bodies six to seven weeks late, in fortnightly batches
- some customers have started paying later than they used to
- a few never pay at all

So the spreadsheet is always too optimistic. The balance it shows for the end of the month is money that has not arrived yet, and a short-term cash crunch (a payroll week that coincides with a big capital payment) is found when it is already in the bank statement.

## The Solution

```bash
python cash_forecast.py
```

1. **Read** the open receivables, two years of invoice history with paid dates, the customer master (segments) and the scheduled payments (payroll, rent, suppliers, loan EMIs, taxes, one-off items) written as dates or recurrence rules in YAML. Column names come from `config.yaml`. Every bad row is reported with a reason, never dropped silently.
2. **Learn each customer's habit:** the chance of being paid in each week before or after the due date, and the chance of never being paid. A customer with only a few past invoices borrows from its segment, and a segment from the whole book (*shrinkage*, explained below). Recent invoices count more than old ones.
3. **Forecast receipts invoice by invoice.** Each open invoice is spread over the coming weeks as probabilities from its customer's habit. For an invoice that is already overdue, only what can still happen is kept (it was not paid in the weeks that have passed). Receipts from invoices not yet raised are added at each customer's recent weekly billing rate.
4. **Build the balance:** opening balance + receipts - scheduled payments, week by week. A Monte Carlo simulation (5,000 runs, fixed seed) draws a payment date, or no payment, for every invoice and gives the P10, P50 and P90 closing balance.
5. **Backtest honestly:** stand at eight past dates, forecast the next 13 weeks of receipts with the due-date method and with this method, and compare both with what actually came in.
6. **Stress it:** the largest customer pays 30 days later, 20% of receipts slip two weeks, an extra Rs 1.5 crore payment. Flag the first week the P50 or P10 balance falls below the minimum buffer, and list the invoices that matter most to that week.

```mermaid
flowchart LR
    A[payment_history.csv<br>2 years, paid dates] --> D[Clean and report<br>bad input]
    B[open_invoices.csv<br>today's receivables] --> D
    C[customers.csv<br>segments] --> D
    D --> E[Payment habit per customer<br>weekly chances + never paid<br>pooled with segment]
    E --> F[Expected receipts per week<br>overdue: condition on<br>not paid yet]
    O[outflows.yaml<br>dates and rules] --> G
    F --> G[13-week balance<br>+ 5,000 simulated runs<br>P10 / P50 / P90]
    G --> H[Scenarios, buffer breach,<br>collections list]
    E --> I[Backtest at 8 past dates<br>vs due-date method]
    H --> J[cash_forecast.xlsx<br>+ charts]
    I --> J
```

Console output from the run on the sample data:

```
As-of date          Mon 14 Dec 2026; forecast to 14 Mar 2027 (13 weeks)
History             5,513 invoices due 15 Jan 2025 to 10 Feb 2027, 120 customers
Input problems      9 reported (sheet 'Data Issues'), 7 rows left out
Open receivables    544 invoices, Rs 15.20 crore (Rs 4.73 crore already overdue)
Payment behaviour   all customers: paid by due date 20%, within 30 days late 75%, never paid within 180 days 2.0%
Little history      16 customers lean mostly on their segment (weight on own history below 50%)

Week  Ending        Receipts     Payments       Closing           P10           P50           P90      Due-date
1     20 Dec     16,953,588   22,030,000    34,923,588    31,199,692    34,959,420    38,587,017    73,069,780
2     27 Dec     14,626,803    8,200,000    41,350,391    37,890,021    41,274,768    44,893,606    73,905,760
3     03 Jan     12,467,251   23,000,000    30,817,643    27,158,727    30,807,420    34,260,254    64,473,190
4     10 Jan     13,007,392   10,650,000    33,175,035    29,192,752    33,163,242    37,080,642    65,391,450
5     17 Jan     14,883,137   13,170,000    34,888,171    30,674,531    34,832,758    39,145,304    78,040,578
6     24 Jan     17,570,377   12,800,000    39,658,548    35,003,306    39,674,802    44,396,085    77,168,215
7     31 Jan     19,468,525   35,500,000    23,627,073    19,273,112    23,704,862    27,779,872    62,180,944
8     07 Feb     15,996,190   10,650,000    28,973,264    25,357,332    29,065,089    32,462,377    66,162,672
9     14 Feb     15,106,545   13,520,000    30,559,809    26,952,066    30,577,252    34,249,525    65,815,741
10    21 Feb     15,535,012   14,550,000    31,544,820    27,942,773    31,662,212    35,308,190    66,431,175
11    28 Feb     15,776,441   23,000,000    24,321,262    20,844,233    24,396,592    27,890,684    58,596,608
12    07 Mar     15,366,415   10,650,000    29,037,677    25,495,436    29,121,662    32,574,692    63,112,042
13    14 Mar     15,125,627   11,420,000    32,743,304    29,308,331    32,792,705    36,077,861    66,857,476

Buffer Rs 2.00 crore: P50 first below in week none, P10 first below in week 7, due-date method never
Collections list    top 20 invoices for week 7: Rs 31,878,630 expected by then, Rs 3,414,920 at risk

Backtest            8 forecast dates, 02 Mar 2026 to 14 Sep 2026, 13 weeks of receipts from the invoices open on each date
                                              Due-date   Behaviour
Average error in the 13-week total                3.6%        0.4%
Overall bias (forecast / actual - 1)             +3.6%       -0.4%
Weekly error (sum of |error| / actual)           56.3%       18.3%
Running-total error (average week)               15.5%        1.4%
Behaviour method closer on the 13-week total at 8 of 8 dates; actual inside its P10-P90 band in 85% of weeks (cumulative), 8 of 8 13-week totals

Scenario                                        Lowest P50    Lowest P10  P50 < buffer  P10 < buffer
Base case                                       23,704,862    19,273,112          none             7
Largest customer pays 30 days later             13,136,382     8,908,639             7             7
20% of receipts slip by 2 weeks                 16,309,962    11,277,200             7             7
Extra outflow Rs 1.5 crore in week 4             8,704,862     4,273,112             4             4
```

## Results

### 1. Only one invoice in five is paid by the due date

![Share of invoices paid by days after the due date](images/payment_behaviour.png)

Across all customers, 20% of invoices are paid by the due date and 75% within 30 days after it; it takes 35 days past the due date to collect 80%. 2.0% are never paid within 180 days. The segments are very different:

| Segment | Customers | Invoices | Median days late (observed) | Paid by due date (observed) | Never paid (observed) | Never paid (model) |
|---|---|---|---|---|---|---|
| OEM / large corporate | 22 | 1,618 | -1 | 54.2% | 0.1% | 0.1% |
| Mid-size manufacturer | 38 | 1,879 | 16 | 9.8% | 0.9% | 0.7% |
| Dealer / distributor | 45 | 1,653 | 26 | 5.6% | 3.1% | 5.0% |
| Government / PSU | 15 | 363 | 50 | 3.5% | 0.0% | 3.9% |
| All customers | 120 | 5,513 | 14 | 21.4% | 1.3% | 2.0% |

*Observed* is a plain count over the two years. *Model* is the recency-weighted, pooled pattern the forecast uses. The model gives dealers more bad debt than the two-year count because the dealers who stopped paying did so in the last 15 months, and recent invoices weigh more. The government figure is a weakness of the method, covered in the limits below.

The `Customer Behaviour` sheet has the same measures for every customer, with a flag. On the sample it flagged 10 customers as **paying later than before** (all 9 planted deteriorating customers, plus one government customer whose change was noise), and 4 customers as **possible bad debt** (4 of the 5 planted bad debts; the fifth has nothing left open because its old invoices were written off).

### 2. The forecast: the due-date method hides a crunch at the end of January

![13-week fan chart of the closing balance](images/cash_fan_chart.png)

The opening balance is Rs 4.0 crore and the treasurer wants at least Rs 2.0 crore in the bank. Week 7 (25 to 31 Jan) carries Rs 3.55 crore of payments: salaries, the final instalment on a CNC machine and the weekly supplier run.

- **Due-date method (amber):** never below Rs 5.86 crore. Week 7 closes at Rs 6.22 crore. Nothing to worry about.
- **Customer behaviour (navy):** week 7 closes at Rs 2.37 crore at the median (P50) and Rs 1.93 crore at P10. In 14% of the 5,000 simulated runs the balance is below the buffer that week.

**What this says:** the gap between the two lines is almost entirely timing. The spreadsheet puts all Rs 4.73 crore of overdue invoices into week 1 (Rs 5.51 crore of receipts that week against Rs 1.70 crore expected from behaviour). The behaviour forecast expects Rs 4.05 crore of the overdue amount to arrive within the 13 weeks, spread over several weeks, and Rs 66.4 lakh of it never to arrive. Over the 13 weeks the due-date method expects Rs 23.60 crore of receipts; the behaviour method Rs 20.19 crore (Rs 14.30 crore from today's invoices, Rs 5.89 crore from invoices still to be raised).

### 3. Backtest: does it beat the due-date method?

![Backtest of both methods against actual receipts](images/backtest.png)

At each of eight past dates (every four weeks from 2 Mar to 14 Sep 2026), the payment habits were re-learned from **only what was known on that date**, and the receipts of the invoices open on that date were forecast for the next 13 weeks with both methods. Then both were compared with what actually came in.

| Forecast date | Actual receipts (Rs crore) | 13-week total error: due-date | 13-week total error: behaviour | Running-total gap: due-date | Running-total gap: behaviour | Weekly error: due-date | Weekly error: behaviour | Actual inside P10-P90 |
|---|---|---|---|---|---|---|---|---|
| 02 Mar 2026 | 13.38 | +3.6% | -0.7% | 14.5% | 1.4% | 57% | 16% | yes |
| 30 Mar 2026 | 13.64 | +4.6% | -0.1% | 14.8% | 1.2% | 50% | 15% | yes |
| 27 Apr 2026 | 11.69 | +4.0% | -0.2% | 16.5% | 1.0% | 57% | 11% | yes |
| 25 May 2026 | 11.96 | +3.8% | -0.4% | 15.5% | 0.9% | 60% | 16% | yes |
| 22 Jun 2026 | 12.29 | +3.1% | -1.0% | 16.1% | 1.4% | 48% | 20% | yes |
| 20 Jul 2026 | 12.76 | +3.5% | -0.1% | 16.6% | 2.2% | 62% | 21% | yes |
| 17 Aug 2026 | 13.76 | +3.2% | -0.6% | 15.2% | 2.0% | 54% | 22% | yes |
| 14 Sep 2026 | 13.75 | +3.1% | -0.2% | 14.8% | 1.3% | 62% | 24% | yes |

*Running-total gap:* the average, over the 13 weeks, of |forecast receipts so far - actual receipts so far|, as a share of the 13-week actual. *Weekly error:* the sum of |weekly forecast - weekly actual| over the 13 weeks, as a share of the 13-week actual.

**What this says:**

- **Over a full 13 weeks the due-date method is only 3% to 5% too high.** Most of the book does get paid within three months, so the total is not where the spreadsheet goes wrong. The 3% to 5% is the bad debt it never allows for.
- **Week by week it is badly wrong.** Its running total was 15.5% ahead of reality on an average week, and its weekly figures were off by 56% in total. The behaviour method's running total was 1.4% off and its weekly figures 18%. A buffer breach is a single-week event, so the timing is what matters.
- **The behaviour method is still wrong in individual weeks.** An 18% weekly error means a forecast of Rs 1.5 crore for a week can easily turn out Rs 1.2 crore or Rs 1.8 crore. That is why the forecast is given as a range, and the actual running total stayed inside the P10-P90 band in 85% of weeks (the band is built to catch about 80%).

**Where it is still wrong**, from the `Backtest` sheet (all eight dates together):

| Segment | Actual (Rs crore) | Due-date method error | Behaviour method error |
|---|---|---|---|
| OEM / large corporate | 57.94 | 0.0% | -0.3% |
| Mid-size manufacturer | 24.27 | +5.7% | +0.4% |
| Dealer / distributor | 9.60 | +18.2% | +1.1% |
| Government / PSU | 11.42 | +5.2% | -4.3% |

- **Government bodies are under-forecast by 4.3%.** They pay very late but they do pay, and they clear a backlog in the last weeks of March (the financial year end). The method has no idea of a year-end rush, and the pooling makes them look slightly like bad debtors (see the limits).
- **Customers who stop paying are caught late.** The largest single miss is Thar Industrial Supplies, a dealer that stopped paying in May 2026: over-forecast by Rs 25.7 lakh across the eight dates, because its history said it paid. The method learns this only as its invoices go unpaid.
- **One-off unpaid invoices from good customers** (Pallava Machine Tools, Summit Hydraulics, Lotus Engineering) are the next largest misses. No pattern-based forecast can see these coming.

### 4. Scenarios and the collections list

| Scenario | Expected receipts in 13 weeks (Rs crore) | Lowest P50 (Rs) | Lowest P10 (Rs) | First week P50 below buffer | First week P10 below buffer |
|---|---|---|---|---|---|
| Base case | 20.19 | 23,704,862 | 19,273,112 | none | 7 |
| Largest customer (Ashoka Motors) pays 30 days later | 19.24 | 13,136,382 | 8,908,639 | 7 | 7 |
| 20% of receipts slip by 2 weeks | 19.58 | 16,309,962 | 11,277,200 | 7 | 7 |
| Extra outflow Rs 1.5 crore on 8 Jan | 20.19 | 8,704,862 | 4,273,112 | 4 | 4 |

**What this says:** the base case is tight but survives at the median. Any one of the three shocks pushes even the median below the buffer: if Ashoka Motors (14% of open receivables) pays a month late, week 7 closes at Rs 1.31 crore at the median. The time to arrange a short-term credit line, or to move the CNC instalment, is now, not in the last week of January.

The `Collections Priority` sheet lists the 20 invoices with the biggest expected receipts by the end of week 7, the first week the P10 balance breaks the buffer. Together they are expected to bring in Rs 3.19 crore by then, with Rs 34.1 lakh still uncertain. The top of the list:

| Rank | Invoice | Customer | Amount (Rs) | Days overdue | Chance received by week 7 | Suggested action |
|---|---|---|---|---|---|---|
| 1 | NPC/26-27/01372 | Ashoka Motors Ltd | 3,652,690 | 8 | 99% | 8 days overdue: call Ashoka Motors Ltd's accounts team and agree a payment date |
| 2 | NPC/26-27/01355 | Summit Railway Workshop | 2,931,920 | 44 | 91% | 44 days overdue: call Summit Railway Workshop's accounts team and agree a payment date |
| 3 | NPC/26-27/01659 | Ashoka Motors Ltd | 2,944,130 | 0 | 88% | Due 17 Jan: confirm it is in Ashoka Motors Ltd's payment run |
| 4 | NPC/26-27/01660 | Ashoka Motors Ltd | 2,692,520 | 0 | 88% | Due 17 Jan: confirm it is in Ashoka Motors Ltd's payment run |
| 5 | NPC/26-27/01773 | Konark Auto Components Ltd | 2,798,210 | 0 | 76% | Due 30 Jan: confirm it is in Konark Auto Components Ltd's payment run |

Set `collections.sort_by: at_risk` to sort by the amount that is still uncertain instead, which puts the invoices where a phone call changes the most at the top.

## How the Method Works, in Plain Words

| Step | What it does | In plain words |
|---|---|---|
| Days late | paid date - due date for every past invoice, from 28 days early to 179 days late; not paid within 180 days = never paid | How each invoice really ended |
| Weekly chance of payment (a *hazard*) | for each week relative to the due date: invoices paid that week / invoices still unpaid at the start of it | "If it is still unpaid by week 3 after the due date, how likely is it to be paid in week 3?" An invoice that is still open counts only for the weeks it has already lived through, so recent invoices are not wrongly counted as late or as bad debt |
| Recency weighting | an invoice due 180 days ago counts half as much as one due today | A customer who has started paying later shows up within months, not years |
| Shrinkage (pooling) | customer chance = (paid + 8 x segment chance) / (invoices at risk + 8) | Each customer gets 8 *virtual invoices* that behave like its segment. A customer with 2 real invoices is 20% its own history and 80% its segment; one with 72 is 90% its own. Segments are pooled with the whole book the same way. A brand-new customer uses its segment, and an unknown one the whole book |
| Overdue invoices | drop the chances for days that have already passed, then rescale | An invoice 40 days overdue cannot be paid on day 10; its chance of never being paid goes up the longer it stays open |
| Weekly receipts | spread each invoice's chances over the calendar weeks from today and multiply by its amount; add up | The expected receipts line, invoice by invoice |
| New billing | each customer's average weekly billing over the last 13 weeks, raised mid-week, with its usual credit terms and payment habit | Receipts from sales not invoiced yet; most of them land in weeks 8 to 13 |
| Monte Carlo | 5,000 runs; in each run every invoice gets one payment day (or never) drawn from its chances | The spread of outcomes: P10 = 1 run in 10 is lower, P90 = 1 run in 10 is higher |
| Due-date method | paid on the due date; already overdue = paid in week 1; more than 180 days overdue = treated as written off | The usual spreadsheet, made slightly fairer by leaving out invoices that are obviously dead |

## What It Handles

| Situation | What the tool does |
|---|---|
| Your own column names and date style | Map them in `open_invoice_columns`, `history_columns` and `customer_columns`; set `dates.dayfirst` for 31/12/2026 dates |
| No invoice date in the history | Taken as due date minus `default_terms_days`, and reported |
| No customer master | Works without segments: customers are pooled with the whole book, and this is reported |
| A customer with little or no history | Uses its segment (or the whole book) through the pooling; flagged on the `Customer Behaviour` sheet |
| Invoices already overdue | Forecast from what can still happen, including a higher chance of never being paid |
| Customers who have started paying later | Recent invoices weigh more; flagged when the median days late rose by 15 days or more |
| Duplicate invoice numbers | Second copy left out and reported |
| Credit notes (negative amounts) | Left out and reported, with a note to net them by hand |
| Impossible dates, blank customers, paid before invoiced | Row left out and reported |
| Open invoice with no due date | Due date set from the invoice date and the customer's usual terms, and reported |
| Payments as dates or rules | `once`, `dates`, `weekly` (any weekday, every N weeks), `monthly` (day 1-31 or `last`, optional months for quarterly), with optional start/end and weekend moves |
| What-if questions | Scenarios in `config.yaml` or on the command line, all simulated with the same random numbers so the differences come only from the scenario |

All 9 problems planted in the sample data appear on the `Data Issues` sheet.

## Output

`output/cash_forecast.xlsx` contains:

| Sheet | Contents |
|---|---|
| Summary | The headline figures from the run |
| 13-Week Forecast | Opening, receipts (open invoices and new billing), payments, closing, P10/P50/P90, chance of breaking the buffer and the due-date method, week by week; payments by category below |
| Customer Behaviour | By segment, then every customer: history counts, weight on own history, chance paid by due date, within 30 days, never; recent change; open and overdue amounts; flag |
| Collections Priority | The invoices that matter most for the first week the P10 balance breaks the buffer, with a suggested action |
| Backtest | Each past forecast date, by segment, the largest misses by customer, and week by week |
| Scenarios | Each scenario's lowest P50/P10 and first breach weeks, and the weekly P50/P10 balance |
| Outflow Schedule | Every scheduled payment date in the 13 weeks |
| Data Issues | Every input problem, with the action taken |

## How to Use

```bash
pip install -r requirements.txt
```

```bash
python make_sample_data.py
```

```bash
python cash_forecast.py
```

With your own files, copy `config.yaml`, change the paths, column names, opening balance and buffer, then run:

```bash
python cash_forecast.py --config my_config.yaml
```

Add a what-if scenario from the command line, for example the largest customer paying 45 days late:

```bash
python cash_forecast.py --delay-customer largest --delay-days 45
```

On the sample data this adds a row to the scenario table: lowest P50 Rs 8,574,472 and lowest P10 Rs 3,661,006, both below the buffer in week 7.

Run the tests:

```bash
python -m pytest
```

| Option | Default | Description |
|---|---|---|
| `--config` | `config.yaml` | Settings: files, column names, cash, behaviour, simulation, scenarios |
| `--open-invoices`, `--history`, `--customers`, `--outflows` | from the config | Override one input file |
| `--as-of` | from the config | Forecast date (week 1 starts on it) |
| `--opening-balance`, `--buffer` | from the config | Bank balance today and the minimum cash buffer (Rs) |
| `--weeks` | `13` | Forecast length |
| `--runs`, `--seed` | `5000`, `42` | Monte Carlo runs and random seed |
| `--delay-customer`, `--delay-days` | none, `30` | Scenario: this customer (`largest` = largest open receivables) pays later |
| `--slip-pct`, `--slip-days` | none, `14` | Scenario: this share of receipts arrives this many days late |
| `--extra-outflow`, `--extra-outflow-date` | none | Scenario: an extra payment (Rs) on a date |
| `--no-backtest` | off | Skip the backtest |
| `--output`, `--images`, `--no-charts` | `output/`, `images/`, off | Where the workbook and charts go |

Main settings in `config.yaml`:

| Setting | Default | Meaning |
|---|---|---|
| `cash.as_of` | `2026-12-14` | Forecast date; blank = the day after the latest date in the data |
| `cash.opening_balance`, `cash.minimum_buffer` | 40,000,000 and 20,000,000 | Rs |
| `behaviour.bad_debt_days` | 180 | Not paid within this many days after the due date = never paid |
| `behaviour.pooling_invoices` | 8 | Strength of the shrinkage towards the segment |
| `behaviour.half_life_days` | 180 | Age at which an invoice counts half |
| `forecast.future_billing` | true | Add receipts from invoices not raised yet, at the recent run rate |
| `simulation.shared_delay_sd_days` | 0 | A random delay per run applied to every customer at once (see the limits) |
| `scenarios` | three examples | `delay_customer` + `delay_days`, `slip_pct` + `slip_days`, `extra_outflow` + `extra_outflow_date`, in any combination |

Scheduled payments are written like this in `data/outflows.yaml`:

```yaml
outflows:
  - name: Salaries
    category: Payroll
    amount: 14800000
    rule: monthly
    day: last
    weekend: previous
  - name: Supplier payment run (raw material, consumables)
    category: Suppliers
    amount: 8200000
    rule: weekly
    weekday: friday
  - name: Advance tax instalment
    category: Taxes
    amount: 6500000
    rule: dates
    dates: [2026-12-15, 2027-03-15]
```

## About the Data and the Limits

The sample data is made up: `make_sample_data.py` creates it with a fixed seed. Narmada Precision Castings is a made-up company with 120 customers in four segments, 5,517 invoices over two years, 546 rows of open receivables and 11 scheduled payment lines. The payment habits (prompt payers, chronic late payers, 9 customers who deteriorate from July 2026, 5 who stop paying, 7 new customers, a government year-end rush) and 9 input problems are planted on purpose. `data/planted_patterns.csv` records each customer's true habit for checking; the forecaster never reads it. The opening balance and buffer were chosen to make the example interesting; they do not affect the backtest.

**The backtest is a best case.** The sample payments were drawn from steady habits of the same kind the model assumes, so a 1% running-total gap on this data does not mean 1% on real data. Real ledgers have disputes, part payments and one-off events, and the error will be larger. Run the backtest on your own history before trusting the range.

Limits of the method:

- **Customers are simulated independently.** In real life a slow month slows everyone down, so the true range is wider. `simulation.shared_delay_sd_days` adds one random delay per run to every customer. With 5 days the backtest band caught 100% of weeks on this data (too wide, because the sample has no market-wide slowdowns), with 0 it caught 85% (target about 80%), so the default here is 0. On real data, start at 0 and raise it until the backtest catches about 80%.
- **Pooling uses the same shape for every segment's long tail.** Few invoices from any segment are still unpaid 100 days after the due date, so those weeks lean on the whole book, where such invoices are mostly bad debts. That makes very slow but reliable payers (government here) look slightly like bad debtors: 3.9% "never paid" against 0% observed, and a 4.3% under-forecast in the backtest.
- **No calendar effects.** A year-end rush, festival-season slowdowns or a customer's fixed payment-run dates are not modelled, only the spread of days late.
- **Full payments only.** A part payment is not modelled; the invoice is treated as unpaid until it is paid in full.
- **New billing is a run rate,** not a sales forecast, and it is not part of the backtest (both methods would use the same figure). Payments are taken as certain.
- **The backtest tests receipts, not the whole balance,** because past bank balances and payments are not in the input.

## Project Structure

```
cash-flow-forecaster/
├── cash_forecast.py          # load, behaviour model, forecast, simulation, backtest, scenarios, workbook, charts
├── make_sample_data.py       # recreates the sample data (fixed seed)
├── config.yaml               # files, column names, cash, behaviour, simulation, backtest, scenarios
├── data/
│   ├── payment_history.csv   # 5,517 invoices over two years, with paid dates
│   ├── open_invoices.csv     # receivables ledger on 14 Dec 2026
│   ├── customers.csv         # customer master with segments
│   ├── outflows.yaml         # scheduled payments: dates and recurrence rules
│   └── planted_patterns.csv  # each customer's true habit (for checking only)
├── tests/
│   └── test_forecast.py      # 8 tests
├── images/                   # charts shown in this README
├── requirements.txt
├── README.md
└── LICENSE
```

## Roadmap

- [ ] Calendar effects: year-end rush, festival months and each customer's payment-run days
- [ ] Part payments and disputed invoices as their own states
- [ ] Forecast scheduled payments with uncertainty too (supplier runs that move with purchases)

---

**Author:** [Swaminathan Narayanan](https://www.linkedin.com/in/swaminathan-narayanan-9781a7154/): Data Analytics | Excel & VBA Automation | Python | SQL | Power BI
