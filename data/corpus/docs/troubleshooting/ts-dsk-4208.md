---
title: "DSK-4208: Forwarding address limit reached"
category: Troubleshooting
last_updated: 2026-02-19
---

# DSK-4208: Forwarding address limit reached

Calderwick Desk shows error DSK-4208 when you try to create a new forwarding address.

## Symptoms

Saving a new forwarding address fails with the message DSK-4208: Forwarding address limit reached.

## Cause

The workspace already has the maximum number of forwarding addresses allowed by its plan.

| Plan | Maximum forwarding addresses |
| --- | --- |
| Starter | 2 |
| Team | 10 |
| Business | 40 |
| Enterprise | 200 |

## Resolution

- Delete forwarding addresses you no longer use. A deleted forwarding address stops counting toward the limit immediately.
- Upgrade the workspace plan under **Settings > Billing > Plan**. The higher limit applies as soon as the upgrade is confirmed.
- On the Enterprise plan, ask your account manager for a higher limit. Requests are reviewed within 3 business days.

> **Note:** Existing forwarding addresses keep working while you are at the limit.

## If the problem continues

Contact support at support@calderwick.example and include the error code DSK-4208, your workspace URL and the time the error appeared. Reports for this error are handled as severity 3.

---

Was this article helpful? [Yes](https://help.calderwick.example/feedback?v=yes) | [No](https://help.calderwick.example/feedback?v=no)
