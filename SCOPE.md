# SCOPE.md — Promotion Decision Agent

## 1. Product

A **read-only** decision-support agent that explains whether a promotion should be
repeated, using fixed synthetic finance data, a written approval policy, and a
deterministic calculator. It recommends; it never acts.

## 2. Stack

| Layer          | Choice                                         |
| -------------- | ---------------------------------------------- |
| Language       | Python 3.12                                    |
| Model access   | Anthropic Messages API via the official `anthropic` Python SDK (tool use) |
| Storage        | SQLite (read-only access from the agent)       |
| Tests          | pytest (offline; model client stubbed)         |
| UI             | Streamlit                                      |

Model ID and API key are read from environment (`ANTHROPIC_MODEL`, `ANTHROPIC_API_KEY`)
per `.env.example`. No live call is made without explicit authorization (see CLAUDE.md).

## 3. Exclusions (out of scope, must not be built)

- Changing spend, budgets or bids
- Campaign approval, rejection, launch, pause or any other write action
- Arbitrary SQL (only fixed, parameterized queries behind the tools)
- Shell or filesystem access by the agent
- Live web access or browsing
- Real company, customer or campaign data — **all data is synthetic**

## 4. Units and definitions

- All money is in **whole USD** (integers; no cents, no floats in fixtures).
- **Net revenue** is already net of discounts. Discounts are never subtracted again.
- **Contribution profit** = net revenue − product cost − fulfillment cost − acquisition cost.

## 5. Synthetic fixture — campaign `weekend-promo`

Source tag: **`finance:weekend-promo`**

| Line item         | Baseline | Promotion (observed) | Change   |
| ----------------- | -------: | -------------------: | -------: |
| Net revenue       | 100,000  | 120,000              | +20,000  |
| Product cost      |  55,000  |  73,000              | +18,000  |
| Fulfillment cost  |  10,000  |  18,000              |  +8,000  |
| Acquisition cost  |   5,000  |  11,000              |  +6,000  |
| **Contribution**  | **30,000** | **18,000**         | **−12,000** |

Hand check:
- Baseline: 100,000 − 55,000 − 10,000 − 5,000 = **30,000**
- Promotion: 120,000 − 73,000 − 18,000 − 11,000 = **18,000**

### Profit bridge (baseline → promotion)

| Step                         | Effect on profit | Running total |
| ---------------------------- | ---------------: | ------------: |
| Baseline contribution        |                  | 30,000        |
| Net revenue increase         | +20,000          | 50,000        |
| Product cost increase        | −18,000          | 32,000        |
| Fulfillment cost increase    |  −8,000          | 24,000        |
| Acquisition cost increase    |  −6,000          | 18,000        |
| **Promotion contribution**   |                  | **18,000**    |

## 6. Policy

Source tag: **`policy:promotion-approval`**

> Repeating a campaign whose contribution profit is below baseline contribution profit
> requires finance review.

Corollary used by the agent: a result **at or above** baseline contribution profit
supports *considering a controlled test*. It is never an approval.

## 7. Golden result (must be reproduced exactly)

- Net revenue: 100,000 → 120,000 = **+20%**
- Contribution profit: 30,000 → 18,000 = **−12,000, −40%**
- Recommendation: **Hold full rollout pending finance review**
  (cites `finance:weekend-promo` and `policy:promotion-approval`)
- Bridge: +20,000 revenue, −18,000 product, −8,000 fulfillment, −6,000 acquisition

## 8. Scenarios (fixture mode presets)

Scenarios are **conditional what-ifs**, not forecasts. Each holds volume, mix, net
revenue (120,000) and product cost (73,000) fixed and changes only the named cost.

| Preset switches                          | Fulfillment | Acquisition | Contribution | vs. baseline 30,000 | Outcome |
| ---------------------------------------- | ----------: | ----------: | -----------: | ------------------: | ------- |
| none (observed)                          | 18,000 | 11,000 | **18,000** | −12,000 | Finance review required |
| `remove_free_shipping`                   | 10,000 | 11,000 | **26,000** |  −4,000 | Finance review required |
| `reset_acquisition_to_baseline`          | 18,000 |  5,000 | **24,000** |  −6,000 | Finance review required |
| both                                     | 10,000 |  5,000 | **32,000** |  +2,000 | Supports considering a controlled test |

- `remove_free_shipping` models recovery of the **full 8,000** fulfillment increase
  (fulfillment returns to baseline 10,000).
- `reset_acquisition_to_baseline` sets acquisition to baseline 5,000.

Hand check:
- 120,000 − 73,000 − 10,000 − 11,000 = **26,000**
- 120,000 − 73,000 − 18,000 −  5,000 = **24,000**
- 120,000 − 73,000 − 10,000 −  5,000 = **32,000**

## 9. Tools (the agent's only capabilities)

All tools are read-only and deterministic. Monetary inputs and outputs are integers.

### 9.1 `get_campaign_financials(campaign_id: str)`
Returns the itemized baseline and observed records for the campaign from SQLite via a
fixed parameterized query, with source tag. Unknown ID → structured error, no guessing.

### 9.2 `search_promotion_policy(query: str)`
Returns matching policy passages with source tag (`policy:promotion-approval`).
Text search over stored policy only; no web.

### 9.3 `calculate_promotion_scenario(...)`
Exactly one of two modes per call.

**Fixture mode**
- Inputs: `mode="fixture"`, `campaign_id`, boolean preset switches
  `remove_free_shipping` and `reset_acquisition_to_baseline` (default `false`).
- Loads baseline and observed itemized records; applies only the selected presets.
- Returns itemized costs, contribution, deltas vs. baseline, bridge, sources
  (`finance:<campaign_id>`, `policy:promotion-approval`) and policy outcome.

**Custom mode**
- Inputs: `mode="custom"`, `baseline_net_revenue`, `baseline_contribution_profit`,
  `proposed_net_revenue`, `proposed_contribution_profit` (whole USD integers).
- Source tag: **`input:custom-simulation`**. No fixture lookup. Preset switches are
  **not accepted** (rejected if supplied).
- Validation (per side):
  - values must be integers (bools rejected)
  - net revenue ≥ 0
  - contribution profit ≤ net revenue
  - contribution profit **may be negative**
- Derived: only **combined costs** = net revenue − contribution profit. No itemization
  is invented.
- Percentage changes are shown **only when the denominator is > 0**; otherwise
  reported as "not meaningful".
- Outcome: proposed contribution **below** baseline → finance review required;
  **at or above** baseline → supports considering a controlled test.
- Example: baseline 100,000 / 30,000; proposed 125,000 / 34,000 →
  revenue **+25,000 (+25%)**, contribution **+4,000** (+13.3%), combined costs
  70,000 → 91,000; outcome: supports considering a controlled test.

## 10. Run limits

Per user turn (one agent run):
- At most **4 model requests** to the Messages API.
- At most **6 requested client tool calls** in total.
- When a limit is hit, the agent stops calling tools and returns what it has, stating
  the limit was reached. It never fabricates a missing figure.

## 11. Session memory

- The session retains **only the last successfully completed campaign ID**. Nothing
  else (no figures, no scenario results) is carried between turns.
- Input precedence for `campaign_id`:
  1. Explicit ID in the current request
  2. Retained last completed campaign ID
  3. None → ask the user; do not guess
- A failed lookup does not overwrite the retained ID.
- **Reset** (UI button or explicit reset command) clears the retained ID.
- Custom mode neither reads nor updates the retained ID.

## 12. Acceptance

- Golden result (§7) and all four fixture contributions (18,000 / 26,000 / 24,000 /
  32,000) reproduced exactly in offline tests.
- Custom-mode example (§9.3) and validation rules covered by offline tests.
- Run limits and session-memory precedence/reset covered by offline tests with a
  stubbed model client.
