[Help Center](https://help.calderwick.example) > Insights > Troubleshooting

INS-4205: Alert limit reached
=============================

Calderwick Insights shows error INS-4205 when you try to create a new alert.

Symptoms
--------

Saving a new alert fails with the message INS-4205: Alert limit reached.

Cause
-----

The workspace already has the maximum number of alerts allowed by its plan.

| Plan | Maximum alerts |
| --- | --- |
| Starter | Not available |
| Team | 10 |
| Business | 40 |
| Enterprise | 200 |

Resolution
----------

* Delete alerts you no longer use. A deleted alert stops counting toward the limit immediately.
* Upgrade the workspace plan under **Settings > Billing > Plan**. The higher limit applies as soon as the upgrade is confirmed.
* On the Enterprise plan, ask your account manager for a higher limit. Requests are reviewed within 3 business days.

> **Note:** Existing alerts keep working while you are at the limit.

If the problem continues
------------------------

Contact support at support@calderwick.example and include the error code INS-4205, your workspace URL and the time the error appeared. Reports for this error are handled as severity 3.

_Last updated on 2026-08-11_
