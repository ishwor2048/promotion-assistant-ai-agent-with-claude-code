-- Synthetic finance fixture for the Promotion Decision Agent (see SCOPE.md §5).
-- All amounts are whole USD. `revenue` is net revenue, already net of discounts.
-- Loaded into an in-memory SQLite database; the connection is switched to
-- query-only mode immediately after this script runs.

CREATE TABLE campaign_financials (
    campaign_id   TEXT    NOT NULL,
    period        TEXT    NOT NULL CHECK (period IN ('baseline', 'observed')),
    revenue       INTEGER NOT NULL CHECK (typeof(revenue) = 'integer' AND revenue >= 0),
    product_cost  INTEGER NOT NULL CHECK (typeof(product_cost) = 'integer' AND product_cost >= 0),
    fulfillment   INTEGER NOT NULL CHECK (typeof(fulfillment) = 'integer' AND fulfillment >= 0),
    acquisition   INTEGER NOT NULL CHECK (typeof(acquisition) = 'integer' AND acquisition >= 0),
    source_id     TEXT    NOT NULL,
    PRIMARY KEY (campaign_id, period)
);

INSERT INTO campaign_financials
    (campaign_id, period, revenue, product_cost, fulfillment, acquisition, source_id)
VALUES
    ('weekend-promo', 'baseline', 100000, 55000, 10000,  5000, 'finance:weekend-promo'),
    ('weekend-promo', 'observed', 120000, 73000, 18000, 11000, 'finance:weekend-promo');
