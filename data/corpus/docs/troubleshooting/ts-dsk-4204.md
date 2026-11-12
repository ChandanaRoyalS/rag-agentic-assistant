---
title: "DSK-4204: Shared inbox limit reached"
category: Troubleshooting
last_updated: 2026-06-15
---

# DSK-4204: Shared inbox limit reached

Calderwick Desk shows error DSK-4204 when you try to create a new shared inbox.

## Symptoms

Saving a new shared inbox fails with the message DSK-4204: Shared inbox limit reached.

## Cause

The workspace already has the maximum number of shared inboxes allowed by its plan.

| Plan | Maximum shared inboxes |
| --- | --- |
| Starter | 1 |
| Team | 5 |
| Business | 20 |
| Enterprise | 100 |

## Resolution

- Delete shared inboxes you no longer use. A deleted shared inbox stops counting toward the limit immediately.
- Upgrade the workspace plan under **Settings > Billing > Plan**. The higher limit applies as soon as the upgrade is confirmed.
- On the Enterprise plan, ask your account manager for a higher limit. Requests are reviewed within 3 business days.

> **Note:** Existing shared inboxes keep working while you are at the limit.

## If the problem continues

Contact support at support@calderwick.example and include the error code DSK-4204, your workspace URL and the time the error appeared. Reports for this error are handled as severity 3.

---

Was this article helpful? [Yes](https://help.calderwick.example/feedback?v=yes) | [No](https://help.calderwick.example/feedback?v=no)
