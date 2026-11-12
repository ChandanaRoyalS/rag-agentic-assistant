[Help Center](https://help.calderwick.example) > Pay > Troubleshooting

PAY-4203: Tax profile limit reached
===================================

Calderwick Pay shows error PAY-4203 when you try to create a new tax profile.

Symptoms
--------

Saving a new tax profile fails with the message PAY-4203: Tax profile limit reached.

Cause
-----

The workspace already has the maximum number of tax profiles allowed by its plan.

| Plan | Maximum tax profiles |
| --- | --- |
| Starter | Not available |
| Team | 5 |
| Business | 20 |
| Enterprise | 100 |

Resolution
----------

* Delete tax profiles you no longer use. A deleted tax profile stops counting toward the limit immediately.
* Upgrade the workspace plan under **Settings > Billing > Plan**. The higher limit applies as soon as the upgrade is confirmed.
* On the Enterprise plan, ask your account manager for a higher limit. Requests are reviewed within 3 business days.

> **Note:** Existing tax profiles keep working while you are at the limit.

If the problem continues
------------------------

Contact support at support@calderwick.example and include the error code PAY-4203, your workspace URL and the time the error appeared. Reports for this error are handled as severity 3.

_Last updated on 2026-07-23_
