-- SQLite: data/processed/banksim.sqlite
SELECT step, SUM(transactions) transactions, SUM(frauds) frauds,
       100.0*SUM(frauds)/SUM(transactions) AS fraud_pct
FROM daily_category_summary GROUP BY step ORDER BY step;
SELECT category, SUM(transactions) transactions, SUM(frauds) frauds,
       100.0*SUM(frauds)/SUM(transactions) AS fraud_pct
FROM daily_category_summary GROUP BY category ORDER BY transactions DESC;
