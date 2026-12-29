-- Rebuilds everything from nothing. Money is integer cents.

CREATE EXTENSION IF NOT EXISTS vector;

DROP SCHEMA IF EXISTS store CASCADE;
CREATE SCHEMA store;

CREATE TABLE store.customers (
    id    text PRIMARY KEY,
    name  text NOT NULL,
    email text NOT NULL UNIQUE
);

CREATE TABLE store.orders (
    id           text PRIMARY KEY,
    customer_id  text NOT NULL REFERENCES store.customers,
    status       text NOT NULL CHECK (status IN ('processing', 'shipped', 'delivered', 'cancelled')),
    ordered_on   date NOT NULL,
    delivered_on date CHECK (delivered_on >= ordered_on),
    delivery_note text NOT NULL,  -- Free text from the delivery company. Not trusted.
    CHECK ((status = 'delivered') = (delivered_on IS NOT NULL))
);

CREATE TABLE store.order_items (
    order_id         text NOT NULL REFERENCES store.orders,
    sku              text NOT NULL,
    name             text NOT NULL,
    quantity         integer NOT NULL CHECK (quantity > 0),
    unit_price_cents integer NOT NULL CHECK (unit_price_cents >= 0),
    discount_cents   integer NOT NULL,  -- For the whole line, not per unit.
    final_sale       boolean NOT NULL,
    opened           boolean NOT NULL,
    PRIMARY KEY (order_id, sku),
    CHECK (discount_cents BETWEEN 0 AND quantity * unit_price_cents)
);

-- 'issued' means the money was paid. 'pending_approval' means nothing was paid yet, but the
-- quantities are reserved, so the same item cannot be requested again.
CREATE TABLE store.refunds (
    id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    order_id     text NOT NULL REFERENCES store.orders,
    status       text NOT NULL CHECK (status IN ('issued', 'pending_approval')),
    reason       text NOT NULL CHECK (reason IN ('damaged', 'late', 'wrong_item', 'changed_mind')),
    amount_cents integer NOT NULL CHECK (amount_cents > 0),
    created_on   date NOT NULL,
    UNIQUE (id, order_id)
);

CREATE TABLE store.refund_items (
    refund_id bigint NOT NULL,
    order_id  text NOT NULL,
    sku       text NOT NULL,
    quantity  integer NOT NULL CHECK (quantity > 0),
    PRIMARY KEY (refund_id, sku),
    FOREIGN KEY (refund_id, order_id) REFERENCES store.refunds (id, order_id),
    FOREIGN KEY (order_id, sku) REFERENCES store.order_items (order_id, sku)
);

-- Filled by index_policies. It holds every document, so each search must filter by status and
-- audience. A few dozen rows need no index.
CREATE TABLE store.policy_passages (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id text NOT NULL,
    version     integer NOT NULL,
    title       text NOT NULL,
    status      text NOT NULL CHECK (status IN ('current', 'superseded')),
    audience    text NOT NULL CHECK (audience IN ('customer', 'internal')),
    heading     text NOT NULL,
    text        text NOT NULL,
    embedding   vector NOT NULL
);
