# Business analysis report: process performance and bottlenecks

Generated 2026-12-20T17:06:15 by the Business Process Excellence Platform.

## Executive summary

870 cases and 7,499 events were analysed for the period 2026-09-01 to 2026-11-29. Completed cases take 15.6 h (median) and 29.5 h at the 90th percentile. SLA compliance at 24 h is 81.7%. The dominant constraint is Legal Review. The composite process performance index is 84.9 out of 100.

## 1. Data and scope

- Source: `/home/sandbox/proj/process-excellence-platform/data/sample_event_log.csv` (synthetic sample data)
- Rows loaded: 7,499 of 7,499 read (0 duplicates dropped, 0 rejected)
- Cases: 870 across 10 activities
- Period: 2026-09-01 to 2026-11-29
- SLA target: 24 hours per case, stage targets: {'Legal Review': 8.0, 'Compliance Check': 4.0}

## 2. Process performance

| metric | value |
|---|---|
| Completed cases | 864 |
| Cycle time, median (h) | 15.56 |
| Cycle time, mean (h) | 17.99 |
| Cycle time, p90 (h) | 29.46 |
| Cycle time, p95 (h) | 36.45 |
| Throughput, average cases/day | 9.6 |
| Throughput trend, last 7 days vs prior (%) | 3.1 |
| SLA compliance (%) | 81.7 |
| First-pass yield (%) | 74.1 |
| Touch-time ratio (%) | 69.1 |
| Process performance index (0-100) | 84.9 |

Index definition: `0.4*SLA compliance + 0.3*first-pass yield + 0.3*min(100, touch ratio/25%)`.

## 3. Actual vs SLA by stage

| activity | occurrences | wait hours mean | service hours mean | total hours mean | sla target hours | within stage sla |
|---|---|---|---|---|---|---|
| Legal Review | 1025 | 4.46 | 5.07 | 9.53 | 8 | 0 |
| Compliance Check | 994 | 0.17 | 1.99 | 2.16 | 4 | 1 |
| Business Approval | 864 | 0.04 | 1.49 | 1.53 | nan | nan |
| Compliance Remediation | 128 | 0.19 | 2.51 | 2.7 | nan | nan |
| Archival | 864 | 0.01 | 0.3 | 0.32 | nan | nan |
| Signature | 864 | 0.01 | 1.01 | 1.02 | nan | nan |
| Registration | 870 | 0.01 | 0.5 | 0.5 | nan | nan |
| Clarification Requested | 156 | 0.01 | 0.5 | 0.52 | nan | nan |
| Request Received | 870 | 0 | 0.3 | 0.3 | nan | nan |
| Case Closed | 864 | 0 | 0.1 | 0.1 | nan | nan |


## 4. Bottlenecks

### By stage

| activity | cases | wait hours total | wait hours mean | wait hours p90 | utilisation | rework rate | bottleneck score |
|---|---|---|---|---|---|---|---|
| Legal Review | 869 | 4,570.78 | 4.46 | 11.84 | 0.8 | 0.18 | 0.97 |
| Compliance Check | 866 | 163.97 | 0.17 | 0.67 | 0.46 | 0.15 | 0.35 |
| Business Approval | 864 | 32.9 | 0.04 | 0 | 0.3 | 0 | 0.12 |
| Signature | 864 | 7.09 | 0.01 | 0 | 0.2 | 0 | 0.08 |
| Compliance Remediation | 115 | 24.22 | 0.19 | 0.69 | 0.15 | 0.11 | 0.07 |
| Archival | 864 | 11.46 | 0.01 | 0 | 0.12 | 0 | 0.05 |
| Clarification Requested | 132 | 2.1 | 0.01 | 0 | 0.04 | 0.18 | 0.04 |
| Registration | 870 | 5.7 | 0.01 | 0 | 0.1 | 0 | 0.04 |
| Request Received | 870 | 0 | 0 | 0 | 0.06 | 0 | 0.02 |
| Case Closed | 864 | 0 | 0 | 0 | 0.04 | 0 | 0.01 |

Score = 0.5 x share of total waiting + 0.3 x normalised utilisation + 0.2 x normalised rework volume (extra passes).

### By resource

| resource | activity | cases | service hours total | utilisation |
|---|---|---|---|---|
| LEG-01 | Legal Review | 326 | 1,746.97 | 0.81 |
| LEG-02 | Legal Review | 323 | 1,740.57 | 0.81 |
| LEG-03 | Legal Review | 317 | 1,705.02 | 0.79 |
| CMP-02 | Compliance Check | 467 | 996.84 | 0.46 |
| CMP-01 | Compliance Check | 466 | 982.7 | 0.46 |
| APR-02 | Business Approval | 429 | 650.82 | 0.3 |
| APR-01 | Business Approval | 435 | 639.1 | 0.3 |
| SIG-02 | Signature | 429 | 444.71 | 0.21 |
| SIG-01 | Signature | 435 | 431.99 | 0.2 |
| REM-01 | Compliance Remediation | 115 | 321.4 | 0.15 |


## 5. Rework

| activity | cases affected | share of cases | extra occurrences | estimated extra hours |
|---|---|---|---|---|
| Legal Review | 132 | 0.15 | 156 | 1,485.9 |
| Compliance Check | 115 | 0.13 | 128 | 276 |
| Clarification Requested | 24 | 0.03 | 24 | 12.4 |
| Compliance Remediation | 13 | 0.01 | 13 | 35.1 |


Backward transitions observed in the log:

| from activity | to activity | occurrences | cases |
|---|---|---|---|
| Clarification Requested | Legal Review | 156 | 132 |
| Compliance Remediation | Compliance Check | 128 | 115 |
| Legal Review | Clarification Requested | 24 | 24 |
| Compliance Check | Compliance Remediation | 13 | 13 |


## 6. SLA-breach risk on open cases

Model: logistic regression on 13 features known at scoring time, trained on completed cases from the earlier part of the period and tested on cases that started after 2026-11-11 13:56:49. Decision threshold 0.65.

| metric | value |
|---|---|
| Training rows | 1,208 |
| Hold-out rows | 303 |
| Hold-out ROC AUC | 0.82 |
| Hold-out Brier score | 0.17 |
| Precision at threshold | 0.58 |
| Recall at threshold | 0.52 |
| Positive rate, train | 0.2 |
| Positive rate, hold-out | 0.23 |

Time-series cross-validation across the whole period: mean ROC AUC 0.81 over 4 folds.

Strongest coefficients (not causal, just association in this data):

| feature | coefficient |
|---|---|
| current_activity_Clarification Requested | 3.16 |
| current_activity_Compliance Check | -1.39 |
| current_activity_Business Approval | -1.1 |
| work_in_progress | 1 |
| priority_high | -0.74 |


Highest-risk open cases:

| case id | risk | band | current activity | elapsed hours | priority | drivers |
|---|---|---|---|---|---|---|
| C-00869 | 0.58 | medium | Registration | 0.65 | normal | priority_normal (+0.68); start_weekday_Sun (+0.68); current_activity_Registration (+0.67) |
| C-00868 | 0.11 | low | Legal Review | 12.08 | normal | priority_normal (+0.68); start_weekday_Sun (+0.68); elapsed_hours (+0.48) |
| C-00861 | 0.06 | low | Legal Review | 13.97 | high | rework_events (+1.09); start_weekday_Sun (+0.68); service_hours_so_far (+0.65) |
| C-00866 | 0.04 | low | Compliance Check | 10.95 | normal | priority_normal (+0.68); start_weekday_Sun (+0.68); elapsed_hours (+0.41) |
| C-00870 | 0.02 | low | Legal Review | 5.16 | high | start_weekday_Sun (+0.68); start_hour (+0.20); service_hours_so_far (+0.13) |
| C-00867 | 0.01 | low | Compliance Check | 10.51 | high | start_weekday_Sun (+0.68); service_hours_so_far (+0.55); elapsed_hours (+0.38) |


## 7. Recommendations

- **Legal Review is the constraint.** It accounts for 95% of all waiting time (4,571 hours over 869 cases, mean wait 4.5 h, p90 11.8 h). Its measured capacity is about 14.2 cases/day (3 people, 5.1 h average handling) against roughly 11.4 arrivals/day at that stage. Check whether adding a reviewer, splitting the review by contract type, or removing the queue step before it moves the number.
- **Rework on Legal Review affects 15% of cases** (132 cases, 156 extra passes, roughly 1,486 extra hours at current wait and handling times). The cheapest fix is usually upstream: the reason the case comes back (missing document, wrong template) rather than the loop itself.
- **SLA compliance is 81.7%** (158 of 864 completed cases missed the 24 h target). Median cycle time is 15.6 h and p90 is 29.5 h, so the tail, not the average, is what breaks the promise.
- **Only 69% of elapsed time is hands-on work** (target 25%). The rest is queueing: process design and staffing decisions, not effort, are what the cycle time responds to.

## 8. Limits of this analysis

- The bundled data is synthetic: a simulation of a document review and approval process. It is useful for exercising the platform, not as evidence about any real organisation.
- Cycle time is measured from the first event to the last event of a case; time before the first recorded event and after the last one is invisible to the log.
- Waiting time is the gap between the previous step's end and the next step's start. If the source log has no end timestamps, waiting is measured start-to-start and service time is reported as unavailable.
- Utilisation is service hours divided by (people x observed window). It assumes people work only on the logged cases and ignores leave, part-time schedules and work outside the log.
- The bottleneck score is a ranking device, not a proof of cause. Use it to decide where to look.
- The risk model is trained on this period's own history. Retrain and re-evaluate it on real data before acting on individual scores, and never treat a score as a decision about a person.
