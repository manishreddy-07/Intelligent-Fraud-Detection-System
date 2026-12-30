-- SQLite: data/processed/analytics.sqlite
SELECT SUM(transactions) AS transactions, SUM(frauds) AS frauds,
       100.0*SUM(frauds)/SUM(transactions) AS fraud_pct FROM hourly_summary;
SELECT hour, transactions, frauds, 100.0*frauds/transactions AS fraud_pct
FROM hourly_summary ORDER BY fraud_pct DESC LIMIT 10;
