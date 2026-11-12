[Help Center](https://help.calderwick.example) > Desk > Troubleshooting

DSK-4202: Routing rule limit reached
====================================

Calderwick Desk shows error DSK-4202 when you try to create a new routing rule.

Symptoms
--------

Saving a new routing rule fails with the message DSK-4202: Routing rule limit reached.

Cause
-----

The workspace already has the maximum number of routing rules allowed by its plan.

| Plan | Maximum routing rules |
| --- | --- |
| Starter | Not available |
| Team | 10 |
| Business | 40 |
| Enterprise | 200 |

Resolution
----------

* Delete routing rules you no longer use. A deleted routing rule stops counting toward the limit immediately.
* Upgrade the workspace plan under **Settings > Billing > Plan**. The higher limit applies as soon as the upgrade is confirmed.
* On the Enterprise plan, ask your account manager for a higher limit. Requests are reviewed within 3 business days.

> **Note:** Existing routing rules keep working while you are at the limit.

If the problem continues
------------------------

Contact support at support@calderwick.example and include the error code DSK-4202, your workspace URL and the time the error appeared. Reports for this error are handled as severity 3.

_Last updated on 2026-07-28_
