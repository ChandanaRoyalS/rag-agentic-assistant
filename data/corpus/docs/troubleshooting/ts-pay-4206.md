# PAY-4206: Invoice template limit reached


*Last updated: 2026-10-23*  


Calderwick Pay shows error PAY-4206 when you try to create a new invoice template.


## Symptoms


Saving a new invoice template fails with the message PAY-4206: Invoice template limit reached.


## Cause


The workspace already has the maximum number of invoice templates allowed by its plan.


| Plan | Maximum invoice templates |
| --- | --- |
| Starter | 2 |
| Team | 10 |
| Business | 40 |
| Enterprise | 200 |


## Resolution


- Delete invoice templates you no longer use. A deleted invoice template stops counting toward the limit immediately.
- Upgrade the workspace plan under **Settings > Billing > Plan**. The higher limit applies as soon as the upgrade is confirmed.
- On the Enterprise plan, ask your account manager for a higher limit. Requests are reviewed within 3 business days.


> **Note:** Existing invoice templates keep working while you are at the limit.


## If the problem continues


Contact support at support@calderwick.example and include the error code PAY-4206, your workspace URL and the time the error appeared. Reports for this error are handled as severity 3.


© 2026 Calderwick, Inc. All rights reserved.
