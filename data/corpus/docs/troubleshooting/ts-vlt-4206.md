[Help Center](https://help.calderwick.example) > Vault > Troubleshooting

VLT-4206: File template limit reached
=====================================

Calderwick Vault shows error VLT-4206 when you try to create a new file template.

Symptoms
--------

Saving a new file template fails with the message VLT-4206: File template limit reached.

Cause
-----

The workspace already has the maximum number of file templates allowed by its plan.

| Plan | Maximum file templates |
| --- | --- |
| Starter | 5 |
| Team | 25 |
| Business | 100 |
| Enterprise | 500 |

Resolution
----------

* Delete file templates you no longer use. A deleted file template stops counting toward the limit immediately.
* Upgrade the workspace plan under **Settings > Billing > Plan**. The higher limit applies as soon as the upgrade is confirmed.
* On the Enterprise plan, ask your account manager for a higher limit. Requests are reviewed within 3 business days.

> **Note:** Existing file templates keep working while you are at the limit.

If the problem continues
------------------------

Contact support at support@calderwick.example and include the error code VLT-4206, your workspace URL and the time the error appeared. Reports for this error are handled as severity 3.

_Last updated on 2026-01-06_
