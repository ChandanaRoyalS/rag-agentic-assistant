[Help Center](https://help.calderwick.example) > Flow > Troubleshooting

FLW-4202: Scheduled run limit reached
=====================================

Calderwick Flow shows error FLW-4202 when you try to create a new scheduled run.

Symptoms
--------

Saving a new scheduled run fails with the message FLW-4202: Scheduled run limit reached.

Cause
-----

The workspace already has the maximum number of scheduled runs allowed by its plan.

| Plan | Maximum scheduled runs |
| --- | --- |
| Starter | Not available |
| Team | 20 |
| Business | 80 |
| Enterprise | 400 |

Resolution
----------

* Delete scheduled runs you no longer use. A deleted scheduled run stops counting toward the limit immediately.
* Upgrade the workspace plan under **Settings > Billing > Plan**. The higher limit applies as soon as the upgrade is confirmed.
* On the Enterprise plan, ask your account manager for a higher limit. Requests are reviewed within 3 business days.

> **Note:** Existing scheduled runs keep working while you are at the limit.

If the problem continues
------------------------

Contact support at support@calderwick.example and include the error code FLW-4202, your workspace URL and the time the error appeared. Reports for this error are handled as severity 3.

_Last updated on 2026-06-06_
