---
title: "PAY-4207: Dunning rule limit reached"
category: Troubleshooting
last_updated: 2026-06-24
---

# PAY-4207: Dunning rule limit reached

Calderwick Pay shows error PAY-4207 when you try to create a new dunning rule.

## Symptoms

Saving a new dunning rule fails with the message PAY-4207: Dunning rule limit reached.

## Cause

The workspace already has the maximum number of dunning rules allowed by its plan.

| Plan | Maximum dunning rules |
| --- | --- |
| Starter | Not available |
| Team | Not available |
| Business | 20 |
| Enterprise | 100 |

## Resolution

- Delete dunning rules you no longer use. A deleted dunning rule stops counting toward the limit immediately.
- Upgrade the workspace plan under **Settings > Billing > Plan**. The higher limit applies as soon as the upgrade is confirmed.
- On the Enterprise plan, ask your account manager for a higher limit. Requests are reviewed within 3 business days.

> **Note:** Existing dunning rules keep working while you are at the limit.

## If the problem continues

Contact support at support@calderwick.example and include the error code PAY-4207, your workspace URL and the time the error appeared. Reports for this error are handled as severity 3.

---

Was this article helpful? [Yes](https://help.calderwick.example/feedback?v=yes) | [No](https://help.calderwick.example/feedback?v=no)
