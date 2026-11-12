[Help Center](https://help.calderwick.example) > Insights > Troubleshooting

INS-4207: Embedded view limit reached
=====================================

Calderwick Insights shows error INS-4207 when you try to create a new embedded view.

Symptoms
--------

Saving a new embedded view fails with the message INS-4207: Embedded view limit reached.

Cause
-----

The workspace already has the maximum number of embedded views allowed by its plan.

| Plan | Maximum embedded views |
| --- | --- |
| Starter | Not available |
| Team | Not available |
| Business | 20 |
| Enterprise | 100 |

Resolution
----------

* Delete embedded views you no longer use. A deleted embedded view stops counting toward the limit immediately.
* Upgrade the workspace plan under **Settings > Billing > Plan**. The higher limit applies as soon as the upgrade is confirmed.
* On the Enterprise plan, ask your account manager for a higher limit. Requests are reviewed within 3 business days.

> **Note:** Existing embedded views keep working while you are at the limit.

If the problem continues
------------------------

Contact support at support@calderwick.example and include the error code INS-4207, your workspace URL and the time the error appeared. Reports for this error are handled as severity 3.

_Last updated on 2026-06-19_
