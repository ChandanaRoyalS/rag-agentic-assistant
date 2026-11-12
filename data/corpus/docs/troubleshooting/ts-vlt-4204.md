[Help Center](https://help.calderwick.example) > Vault > Troubleshooting

VLT-4204: Legal hold limit reached
==================================

Calderwick Vault shows error VLT-4204 when you try to create a new legal hold.

Symptoms
--------

Saving a new legal hold fails with the message VLT-4204: Legal hold limit reached.

Cause
-----

The workspace already has the maximum number of legal holds allowed by its plan.

| Plan | Maximum legal holds |
| --- | --- |
| Starter | Not available |
| Team | Not available |
| Business | Not available |
| Enterprise | 100 |

Resolution
----------

* Delete legal holds you no longer use. A deleted legal hold stops counting toward the limit immediately.
* Upgrade the workspace plan under **Settings > Billing > Plan**. The higher limit applies as soon as the upgrade is confirmed.
* On the Enterprise plan, ask your account manager for a higher limit. Requests are reviewed within 3 business days.

> **Note:** Existing legal holds keep working while you are at the limit.

If the problem continues
------------------------

Contact support at support@calderwick.example and include the error code VLT-4204, your workspace URL and the time the error appeared. Reports for this error are handled as severity 3.

_Last updated on 2026-06-08_
