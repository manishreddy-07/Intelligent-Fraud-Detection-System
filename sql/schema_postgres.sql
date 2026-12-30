CREATE SCHEMA IF NOT EXISTS fraud;
CREATE TABLE IF NOT EXISTS fraud.transactions (
 dataset text NOT NULL CHECK(dataset IN ('openml','banksim')),
 transaction_id bigint NOT NULL CHECK(transaction_id>=0),
 event_time bigint NOT NULL CHECK(event_time>=0),
 period integer NOT NULL CHECK(period>=0),
 split text NOT NULL CHECK(split IN ('train','validation','test')),
 amount double precision NOT NULL CHECK(amount>=0),
 category text,
 actual_fraud boolean NOT NULL,
 PRIMARY KEY(dataset,transaction_id)
) PARTITION BY LIST(dataset);
CREATE TABLE IF NOT EXISTS fraud.transactions_openml PARTITION OF fraud.transactions FOR VALUES IN ('openml');
CREATE TABLE IF NOT EXISTS fraud.transactions_banksim PARTITION OF fraud.transactions FOR VALUES IN ('banksim');
CREATE INDEX IF NOT EXISTS transactions_period_idx ON fraud.transactions(dataset,period);
CREATE INDEX IF NOT EXISTS transactions_split_idx ON fraud.transactions(dataset,split);
CREATE TABLE IF NOT EXISTS fraud.replay (
 dataset text NOT NULL,
 transaction_id bigint NOT NULL,
 calibrated_score double precision NOT NULL CHECK(calibrated_score BETWEEN 0 AND 1),
 review_cost boolean NOT NULL,
 review_f1 boolean NOT NULL,
 review_default boolean NOT NULL,
 features jsonb NOT NULL,
 PRIMARY KEY(dataset,transaction_id),
 FOREIGN KEY(dataset,transaction_id) REFERENCES fraud.transactions(dataset,transaction_id)
);
CREATE OR REPLACE VIEW fraud.dataset_summary AS
 SELECT dataset, count(*) AS transactions, count(*) FILTER(WHERE actual_fraud) AS frauds,
 sum(amount) AS total_amount FROM fraud.transactions GROUP BY dataset;
CREATE OR REPLACE VIEW fraud.period_summary AS
 SELECT dataset,period,count(*) AS transactions,count(*) FILTER(WHERE actual_fraud) AS frauds,
 sum(amount) AS total_amount FROM fraud.transactions GROUP BY dataset,period;
CREATE OR REPLACE VIEW fraud.replay_summary AS
 SELECT t.dataset,count(*) AS transactions,count(*) FILTER(WHERE t.actual_fraud) AS frauds,
 count(*) FILTER(WHERE r.review_cost AND t.actual_fraud) AS tp,
 count(*) FILTER(WHERE r.review_cost AND NOT t.actual_fraud) AS fp,
 count(*) FILTER(WHERE NOT r.review_cost AND t.actual_fraud) AS fn,
 count(*) FILTER(WHERE NOT r.review_cost AND NOT t.actual_fraud) AS tn
 FROM fraud.replay r JOIN fraud.transactions t USING(dataset,transaction_id) GROUP BY t.dataset;
