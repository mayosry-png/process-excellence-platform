-- Ready-made SQL for anyone who wants the numbers without Python:
-- Metabase, DBeaver, sqlite3, Superset, Power BI's SQLite connector, and so on.
--
-- Every query assumes the tables created by the app (see sql/schema.sql).
-- Replace 24 with your own SLA in hours.
-- Hours are computed with julianday(), which is SQLite's date arithmetic.

-- 1. Cycle time per case (first event to last event) and whether it met the SLA.
WITH case_span AS (
    SELECT
        case_id,
        MIN(ts)                                          AS start_ts,
        MAX(COALESCE(end_ts, ts))                        AS end_ts,
        COUNT(*)                                         AS events
    FROM events
    GROUP BY case_id
),
last_step AS (
    SELECT case_id, activity AS last_activity
    FROM (
        SELECT case_id, activity,
               ROW_NUMBER() OVER (PARTITION BY case_id ORDER BY ts DESC) AS rn
        FROM events
    )
    WHERE rn = 1
)
SELECT
    s.case_id,
    s.start_ts,
    s.end_ts,
    ROUND((julianday(s.end_ts) - julianday(s.start_ts)) * 24.0, 2)            AS cycle_hours,
    l.last_activity,
    CASE WHEN l.last_activity = 'Case Closed'
              AND (julianday(s.end_ts) - julianday(s.start_ts)) * 24.0 > 24
         THEN 1 ELSE 0 END                                                    AS breached_sla
FROM case_span s
JOIN last_step l ON l.case_id = s.case_id
ORDER BY cycle_hours DESC;

-- 2. SLA compliance for completed cases.
WITH case_span AS (
    SELECT case_id, MIN(ts) AS start_ts, MAX(COALESCE(end_ts, ts)) AS end_ts
    FROM events GROUP BY case_id
),
last_step AS (
    SELECT case_id, activity AS last_activity
    FROM (
        SELECT case_id, activity,
               ROW_NUMBER() OVER (PARTITION BY case_id ORDER BY ts DESC) AS rn
        FROM events
    ) WHERE rn = 1
)
SELECT
    COUNT(*)                                                                  AS completed_cases,
    SUM(CASE WHEN (julianday(s.end_ts) - julianday(s.start_ts)) * 24.0 <= 24 THEN 1 ELSE 0 END) AS met_sla,
    SUM(CASE WHEN (julianday(s.end_ts) - julianday(s.start_ts)) * 24.0 >  24 THEN 1 ELSE 0 END) AS breached_sla,
    ROUND(100.0 * SUM(CASE WHEN (julianday(s.end_ts) - julianday(s.start_ts)) * 24.0 <= 24 THEN 1 ELSE 0 END)
          / COUNT(*), 1)                                                      AS compliance_pct
FROM case_span s
JOIN last_step l ON l.case_id = s.case_id
WHERE l.last_activity = 'Case Closed';

-- 3. Throughput per day.
WITH case_span AS (
    SELECT case_id, MAX(COALESCE(end_ts, ts)) AS end_ts
    FROM events GROUP BY case_id
),
last_step AS (
    SELECT case_id, activity AS last_activity
    FROM (
        SELECT case_id, activity,
               ROW_NUMBER() OVER (PARTITION BY case_id ORDER BY ts DESC) AS rn
        FROM events
    ) WHERE rn = 1
)
SELECT
    substr(s.end_ts, 1, 10) AS day,
    COUNT(*)                AS cases_completed
FROM case_span s
JOIN last_step l ON l.case_id = s.case_id
WHERE l.last_activity = 'Case Closed'
GROUP BY day
ORDER BY day;

-- 4. Time spent per stage: waiting (gap since the previous step ended) and working.
WITH steps AS (
    SELECT
        case_id,
        activity,
        ts,
        end_ts,
        LAG(COALESCE(end_ts, ts)) OVER (PARTITION BY case_id ORDER BY ts) AS previous_end
    FROM events
)
SELECT
    activity,
    COUNT(*)                                                                   AS occurrences,
    COUNT(DISTINCT case_id)                                                    AS cases,
    ROUND(AVG(MAX(0, (julianday(ts) - julianday(COALESCE(previous_end, ts))) * 24.0)), 2) AS avg_wait_hours,
    ROUND(SUM(MAX(0, (julianday(ts) - julianday(COALESCE(previous_end, ts))) * 24.0)), 1) AS total_wait_hours,
    ROUND(AVG(CASE WHEN end_ts IS NOT NULL
                   THEN (julianday(end_ts) - julianday(ts)) * 24.0 END), 2)    AS avg_service_hours
FROM steps
GROUP BY activity
ORDER BY total_wait_hours DESC;

-- 5. Bottleneck ranking by queueing delay.
WITH steps AS (
    SELECT case_id, activity, ts,
           LAG(COALESCE(end_ts, ts)) OVER (PARTITION BY case_id ORDER BY ts) AS previous_end
    FROM events
),
waiting AS (
    SELECT activity,
           SUM(MAX(0, (julianday(ts) - julianday(COALESCE(previous_end, ts))) * 24.0)) AS total_wait_hours
    FROM steps GROUP BY activity
)
SELECT
    activity,
    ROUND(total_wait_hours, 1)                                                  AS total_wait_hours,
    ROUND(100.0 * total_wait_hours / (SELECT SUM(total_wait_hours) FROM waiting), 1) AS pct_of_all_waiting
FROM waiting
ORDER BY total_wait_hours DESC;

-- 6. Rework: stages that repeat inside the same case.
SELECT
    case_id,
    activity,
    COUNT(*) AS times_seen
FROM events
GROUP BY case_id, activity
HAVING COUNT(*) > 1
ORDER BY times_seen DESC, case_id;

-- 7. Rework hotspots.
SELECT
    activity,
    COUNT(*)              AS cases_with_repeat,
    SUM(times_seen - 1)   AS extra_passes
FROM (
    SELECT case_id, activity, COUNT(*) AS times_seen
    FROM events
    GROUP BY case_id, activity
    HAVING COUNT(*) > 1
)
GROUP BY activity
ORDER BY extra_passes DESC;

-- 8. Workload per person and share of the observed period they were busy.
WITH span AS (
    SELECT (julianday(MAX(COALESCE(end_ts, ts))) - julianday(MIN(ts))) * 24.0 AS hours FROM events
)
SELECT
    resource,
    COUNT(*)                                                                   AS occurrences,
    COUNT(DISTINCT case_id)                                                    AS cases,
    ROUND(SUM((julianday(end_ts) - julianday(ts)) * 24.0), 1)                  AS service_hours,
    ROUND(100.0 * SUM((julianday(end_ts) - julianday(ts)) * 24.0) / (SELECT hours FROM span), 1) AS utilisation_pct
FROM events
WHERE resource IS NOT NULL AND end_ts IS NOT NULL
GROUP BY resource
ORDER BY service_hours DESC;
