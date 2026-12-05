-- table fraud_transactions 
CREATE TABLE fraud_transactions (
    transaction_id VARCHAR(30) PRIMARY KEY,
    user_id VARCHAR(30),
    transaction_amount NUMERIC(12,2),
    transaction_type VARCHAR(50),
    transaction_timestamp TIMESTAMP,
    account_balance NUMERIC(14,2),
    device_type VARCHAR(30),
    location VARCHAR(50),
    merchant_category VARCHAR(50),
    ip_address_flag INTEGER,
    previous_fraudulent_activity INTEGER,
    daily_transaction_count INTEGER,
    avg_transaction_amount_7d NUMERIC(12,2),
    failed_transaction_count_7d INTEGER,
    card_type VARCHAR(30),
    card_age INTEGER,
    transaction_distance NUMERIC(12,2),
    authentication_method VARCHAR(30),
    risk_score NUMERIC(8,4),
    is_weekend INTEGER,
    fraud_label INTEGER
);

select * from fraud_transactions;

-- loadind csv dataset 
COPY fraud_transactions (
    transaction_id,
    user_id,
    transaction_amount,
    transaction_type,
    transaction_timestamp,
    account_balance,
    device_type,
    location,
    merchant_category,
    ip_address_flag,
    previous_fraudulent_activity,
    daily_transaction_count,
    avg_transaction_amount_7d,
    failed_transaction_count_7d,
    card_type,
    card_age,
    transaction_distance,
    authentication_method,
    risk_score,
    is_weekend,
    fraud_label
)
FROM 'C:\sonali\synthetic_fraud_dataset.csv'
DELIMITER ','
CSV HEADER;

-- verifying the dataset 
select * from fraud_transactions
limit 10;

select count(*) total_transactions
from fraud_transactions;

-- checking the missing values 
SELECT
    COUNT(*) FILTER (WHERE transaction_id IS NULL) AS missing_transaction_id,
    COUNT(*) FILTER (WHERE user_id IS NULL) AS missing_user_id,
    COUNT(*) FILTER (WHERE transaction_amount IS NULL) AS missing_amount,
    COUNT(*) FILTER (WHERE transaction_timestamp IS NULL) AS missing_timestamp,
    COUNT(*) FILTER (WHERE fraud_label IS NULL) AS missing_fraud_label
FROM fraud_transactions;
-- checking duplicate transaction ids 
SELECT
    transaction_id,
    COUNT(*) AS duplicate_count
FROM fraud_transactions
GROUP BY transaction_id
HAVING COUNT(*) > 1;

-- fraud label validation 
SELECT
    fraud_label,
    COUNT(*) AS records
FROM fraud_transactions
GROUP BY fraud_label;

-- Invalid values check
SELECT *
FROM fraud_transactions
WHERE transaction_amount < 0
   OR account_balance < 0
   OR risk_score < 0
   OR risk_score > 1
   OR fraud_label NOT IN (0, 1)
   OR ip_address_flag NOT IN (0, 1)
   OR is_weekend NOT IN (0, 1);

-- Overall KPI analysis
SELECT
    COUNT(*) AS total_transactions,

    SUM(CASE
        WHEN fraud_label = 1 THEN 1
        ELSE 0
    END) AS fraudulent_transactions,

    SUM(CASE
        WHEN fraud_label = 0 THEN 1
        ELSE 0
    END) AS genuine_transactions,

    ROUND(
        100.0 * SUM(CASE WHEN fraud_label = 1 THEN 1 ELSE 0 END)
        / NULLIF(COUNT(*), 0),
        2
    ) AS fraud_rate_percentage,

    ROUND(SUM(transaction_amount), 2) AS total_transaction_amount,

    ROUND(
        SUM(CASE
            WHEN fraud_label = 1 THEN transaction_amount
            ELSE 0
        END),
        2
    ) AS fraudulent_transaction_amount

FROM fraud_transactions;

-- Transaction type analysis
SELECT
    transaction_type,
    COUNT(*) AS total_transactions,
    SUM(fraud_label) AS fraudulent_transactions,

    ROUND(
        100.0 * SUM(fraud_label) / NULLIF(COUNT(*), 0),
        2
    ) AS fraud_rate_percentage,

    ROUND(SUM(transaction_amount), 2) AS transaction_amount,

    ROUND(
        SUM(CASE
            WHEN fraud_label = 1 THEN transaction_amount
            ELSE 0
        END),
        2
    ) AS fraud_amount

FROM fraud_transactions
GROUP BY transaction_type
ORDER BY fraud_rate_percentage DESC;

-- Location-wise fraud
SELECT
    location,
    COUNT(*) AS total_transactions,
    SUM(fraud_label) AS fraudulent_transactions,

    ROUND(
        100.0 * SUM(fraud_label) / NULLIF(COUNT(*), 0),
        2
    ) AS fraud_rate_percentage,

    ROUND(
        SUM(CASE
            WHEN fraud_label = 1 THEN transaction_amount
            ELSE 0
        END),
        2
    ) AS fraud_amount

FROM fraud_transactions
GROUP BY location
ORDER BY fraud_rate_percentage DESC;

-- Merchant category analysis 
SELECT
    merchant_category,
    COUNT(*) AS total_transactions,
    SUM(fraud_label) AS fraudulent_transactions,

    ROUND(
        100.0 * SUM(fraud_label) / NULLIF(COUNT(*), 0),
        2
    ) AS fraud_rate_percentage,

    ROUND(AVG(transaction_amount), 2) AS average_transaction_amount

FROM fraud_transactions
GROUP BY merchant_category
ORDER BY fraud_rate_percentage DESC;

-- device type analysis 
SELECT
    device_type,
    COUNT(*) AS total_transactions,
    SUM(fraud_label) AS fraudulent_transactions,

    ROUND(
        100.0 * SUM(fraud_label) / NULLIF(COUNT(*), 0),
        2
    ) AS fraud_rate_percentage

FROM fraud_transactions
GROUP BY device_type
ORDER BY fraud_rate_percentage DESC;

-- authentication method analysis 
SELECT
    authentication_method,
    COUNT(*) AS total_transactions,
    SUM(fraud_label) AS fraudulent_transactions,

    ROUND(
        100.0 * SUM(fraud_label) / NULLIF(COUNT(*), 0),
        2
    ) AS fraud_rate_percentage

FROM fraud_transactions
GROUP BY authentication_method
ORDER BY fraud_rate_percentage DESC;

-- Risk-score category
SELECT
    CASE
        WHEN risk_score < 0.30 THEN 'Low Risk'
        WHEN risk_score < 0.70 THEN 'Medium Risk'
        ELSE 'High Risk'
    END AS risk_level,

    COUNT(*) AS total_transactions,
    SUM(fraud_label) AS fraudulent_transactions,

    ROUND(
        100.0 * SUM(fraud_label) / NULLIF(COUNT(*), 0),
        2
    ) AS fraud_rate_percentage,

    ROUND(AVG(transaction_amount), 2) AS average_transaction_amount

FROM fraud_transactions
GROUP BY
    CASE
        WHEN risk_score < 0.30 THEN 'Low Risk'
        WHEN risk_score < 0.70 THEN 'Medium Risk'
        ELSE 'High Risk'
    END
ORDER BY fraud_rate_percentage DESC;

-- Failed transaction analysis
SELECT
    failed_transaction_count_7d,
    COUNT(*) AS total_transactions,
    SUM(fraud_label) AS fraudulent_transactions,

    ROUND(
        100.0 * SUM(fraud_label) / NULLIF(COUNT(*), 0),
        2
    ) AS fraud_rate_percentage

FROM fraud_transactions
GROUP BY failed_transaction_count_7d
ORDER BY failed_transaction_count_7d;

-- Flagged IP analysis
SELECT
    CASE
        WHEN ip_address_flag = 1 THEN 'Flagged IP'
        ELSE 'Normal IP'
    END AS ip_status,

    COUNT(*) AS total_transactions,
    SUM(fraud_label) AS fraudulent_transactions,

    ROUND(
        100.0 * SUM(fraud_label) / NULLIF(COUNT(*), 0),
        2
    ) AS fraud_rate_percentage

FROM fraud_transactions
GROUP BY ip_address_flag
ORDER BY fraud_rate_percentage DESC;

-- Previous fraudulent activity
SELECT
    CASE
        WHEN previous_fraudulent_activity = 1
            THEN 'Previous Fraud Found'
        ELSE 'No Previous Fraud'
    END AS previous_fraud_status,

    COUNT(*) AS total_transactions,
    SUM(fraud_label) AS fraudulent_transactions,

    ROUND(
        100.0 * SUM(fraud_label) / NULLIF(COUNT(*), 0),
        2
    ) AS fraud_rate_percentage

FROM fraud_transactions
GROUP BY previous_fraudulent_activity;

-- Weekend vs weekday 
SELECT
    CASE
        WHEN is_weekend = 1 THEN 'Weekend'
        ELSE 'Weekday'
    END AS day_type,

    COUNT(*) AS total_transactions,
    SUM(fraud_label) AS fraudulent_transactions,

    ROUND(
        100.0 * SUM(fraud_label) / NULLIF(COUNT(*), 0),
        2
    ) AS fraud_rate_percentage

FROM fraud_transactions
GROUP BY is_weekend;

-- Monthly fraud trend
SELECT
    DATE_TRUNC('month', transaction_timestamp)::DATE AS transaction_month,
    COUNT(*) AS total_transactions,
    SUM(fraud_label) AS fraudulent_transactions,

    ROUND(
        100.0 * SUM(fraud_label) / NULLIF(COUNT(*), 0),
        2
    ) AS fraud_rate_percentage,

    ROUND(
        SUM(CASE
            WHEN fraud_label = 1 THEN transaction_amount
            ELSE 0
        END),
        2
    ) AS fraud_amount

FROM fraud_transactions
GROUP BY DATE_TRUNC('month', transaction_timestamp)
ORDER BY transaction_month;

-- Hour-wise fraud analysis 
SELECT
    EXTRACT(HOUR FROM transaction_timestamp)::INTEGER AS transaction_hour,
    COUNT(*) AS total_transactions,
    SUM(fraud_label) AS fraudulent_transactions,

    ROUND(
        100.0 * SUM(fraud_label) / NULLIF(COUNT(*), 0),
        2
    ) AS fraud_rate_percentage

FROM fraud_transactions
GROUP BY EXTRACT(HOUR FROM transaction_timestamp)
ORDER BY transaction_hour;

-- High-risk fraudulent transactions 
SELECT
    transaction_id,
    user_id,
    transaction_timestamp,
    transaction_amount,
    transaction_type,
    location,
    merchant_category,
    failed_transaction_count_7d,
    risk_score,
    authentication_method
FROM fraud_transactions
WHERE fraud_label = 1
  AND risk_score >= 0.70
ORDER BY risk_score DESC, transaction_amount DESC
LIMIT 100;

-- Users with highest fraudulent amount 
SELECT
    user_id,
    COUNT(*) AS total_transactions,
    SUM(fraud_label) AS fraudulent_transactions,

    ROUND(
        SUM(CASE
            WHEN fraud_label = 1 THEN transaction_amount
            ELSE 0
        END),
        2
    ) AS total_fraud_amount,

    MAX(risk_score) AS maximum_risk_score

FROM fraud_transactions
GROUP BY user_id
HAVING SUM(fraud_label) > 0
ORDER BY total_fraud_amount DESC
LIMIT 20; 

