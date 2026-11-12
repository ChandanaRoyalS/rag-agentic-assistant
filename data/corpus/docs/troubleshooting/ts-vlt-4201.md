---
title: "VLT-4201: Shared folder limit reached"
category: Troubleshooting
last_updated: 2026-10-16
---

# VLT-4201: Shared folder limit reached

Calderwick Vault shows error VLT-4201 when you try to create a new shared folder.

## Symptoms

Saving a new shared folder fails with the message VLT-4201: Shared folder limit reached.

## Cause

The workspace already has the maximum number of shared folders allowed by its plan.

| Plan | Maximum shared folders |
| --- | --- |
| Starter | 5 |
| Team | 25 |
| Business | 100 |
| Enterprise | 500 |

## Resolution

- Delete shared folders you no longer use. A deleted shared folder stops counting toward the limit immediately.
- Upgrade the workspace plan under **Settings > Billing > Plan**. The higher limit applies as soon as the upgrade is confirmed.
- On the Enterprise plan, ask your account manager for a higher limit. Requests are reviewed within 3 business days.

> **Note:** Existing shared folders keep working while you are at the limit.

## If the problem continues

Contact support at support@calderwick.example and include the error code VLT-4201, your workspace URL and the time the error appeared. Reports for this error are handled as severity 3.

---

Was this article helpful? [Yes](https://help.calderwick.example/feedback?v=yes) | [No](https://help.calderwick.example/feedback?v=no)
