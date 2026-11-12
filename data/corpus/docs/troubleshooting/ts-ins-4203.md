---
title: "INS-4203: Data source limit reached"
category: Troubleshooting
last_updated: 2026-07-11
---

# INS-4203: Data source limit reached

Calderwick Insights shows error INS-4203 when you try to create a new data source.

## Symptoms

Saving a new data source fails with the message INS-4203: Data source limit reached.

## Cause

The workspace already has the maximum number of data sources allowed by its plan.

| Plan | Maximum data sources |
| --- | --- |
| Starter | 2 |
| Team | 10 |
| Business | 40 |
| Enterprise | 200 |

## Resolution

- Delete data sources you no longer use. A deleted data source stops counting toward the limit immediately.
- Upgrade the workspace plan under **Settings > Billing > Plan**. The higher limit applies as soon as the upgrade is confirmed.
- On the Enterprise plan, ask your account manager for a higher limit. Requests are reviewed within 3 business days.

> **Note:** Existing data sources keep working while you are at the limit.

## If the problem continues

Contact support at support@calderwick.example and include the error code INS-4203, your workspace URL and the time the error appeared. Reports for this error are handled as severity 3.

---

Was this article helpful? [Yes](https://help.calderwick.example/feedback?v=yes) | [No](https://help.calderwick.example/feedback?v=no)
