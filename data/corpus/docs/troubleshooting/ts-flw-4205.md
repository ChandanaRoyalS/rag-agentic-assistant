---
title: "FLW-4205: Approval step limit reached"
category: Troubleshooting
last_updated: 2026-04-15
---

# FLW-4205: Approval step limit reached

Calderwick Flow shows error FLW-4205 when you try to create a new approval step.

## Symptoms

Saving a new approval step fails with the message FLW-4205: Approval step limit reached.

## Cause

The workspace already has the maximum number of approval steps allowed by its plan.

| Plan | Maximum approval steps |
| --- | --- |
| Starter | Not available |
| Team | Not available |
| Business | 20 |
| Enterprise | 100 |

## Resolution

- Delete approval steps you no longer use. A deleted approval step stops counting toward the limit immediately.
- Upgrade the workspace plan under **Settings > Billing > Plan**. The higher limit applies as soon as the upgrade is confirmed.
- On the Enterprise plan, ask your account manager for a higher limit. Requests are reviewed within 3 business days.

> **Note:** Existing approval steps keep working while you are at the limit.

## If the problem continues

Contact support at support@calderwick.example and include the error code FLW-4205, your workspace URL and the time the error appeared. Reports for this error are handled as severity 3.

---

Was this article helpful? [Yes](https://help.calderwick.example/feedback?v=yes) | [No](https://help.calderwick.example/feedback?v=no)
