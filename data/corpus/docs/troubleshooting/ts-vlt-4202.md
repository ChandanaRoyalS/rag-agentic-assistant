[Help Center](https://help.calderwick.example) > Vault > Troubleshooting

VLT-4202: Share link limit reached
==================================

Calderwick Vault shows error VLT-4202 when you try to create a new share link.

Symptoms
--------

Saving a new share link fails with the message VLT-4202: Share link limit reached.

Cause
-----

The workspace already has the maximum number of share links allowed by its plan.

| Plan | Maximum share links |
| --- | --- |
| Starter | 10 |
| Team | 50 |
| Business | 200 |
| Enterprise | 1,000 |

Resolution
----------

* Delete share links you no longer use. A deleted share link stops counting toward the limit immediately.
* Upgrade the workspace plan under **Settings > Billing > Plan**. The higher limit applies as soon as the upgrade is confirmed.
* On the Enterprise plan, ask your account manager for a higher limit. Requests are reviewed within 3 business days.

> **Note:** Existing share links keep working while you are at the limit.

If the problem continues
------------------------

Contact support at support@calderwick.example and include the error code VLT-4202, your workspace URL and the time the error appeared. Reports for this error are handled as severity 3.

_Last updated on 2026-01-15_
