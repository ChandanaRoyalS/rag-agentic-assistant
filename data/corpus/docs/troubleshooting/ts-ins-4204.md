---
title: "INS-4204: Custom metric limit reached"
category: Troubleshooting
last_updated: 2026-04-28
---

# INS-4204: Custom metric limit reached

Calderwick Insights shows error INS-4204 when you try to create a new custom metric.

## Symptoms

Saving a new custom metric fails with the message INS-4204: Custom metric limit reached.

## Cause

The workspace already has the maximum number of custom metrics allowed by its plan.

| Plan | Maximum custom metrics |
| --- | --- |
| Starter | Not available |
| Team | 25 |
| Business | 100 |
| Enterprise | 500 |

## Resolution

- Delete custom metrics you no longer use. A deleted custom metric stops counting toward the limit immediately.
- Upgrade the workspace plan under **Settings > Billing > Plan**. The higher limit applies as soon as the upgrade is confirmed.
- On the Enterprise plan, ask your account manager for a higher limit. Requests are reviewed within 3 business days.

> **Note:** Existing custom metrics keep working while you are at the limit.

## If the problem continues

Contact support at support@calderwick.example and include the error code INS-4204, your workspace URL and the time the error appeared. Reports for this error are handled as severity 3.

---

Was this article helpful? [Yes](https://help.calderwick.example/feedback?v=yes) | [No](https://help.calderwick.example/feedback?v=no)
