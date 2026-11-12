# PAY-4208: Payment link limit reached


*Last updated: 2026-03-15*  


Calderwick Pay shows error PAY-4208 when you try to create a new payment link.


## Symptoms


Saving a new payment link fails with the message PAY-4208: Payment link limit reached.


## Cause


The workspace already has the maximum number of payment links allowed by its plan.


| Plan | Maximum payment links |
| --- | --- |
| Starter | 10 |
| Team | 50 |
| Business | 200 |
| Enterprise | 1,000 |


## Resolution


- Delete payment links you no longer use. A deleted payment link stops counting toward the limit immediately.
- Upgrade the workspace plan under **Settings > Billing > Plan**. The higher limit applies as soon as the upgrade is confirmed.
- On the Enterprise plan, ask your account manager for a higher limit. Requests are reviewed within 3 business days.


> **Note:** Existing payment links keep working while you are at the limit.


## If the problem continues


Contact support at support@calderwick.example and include the error code PAY-4208, your workspace URL and the time the error appeared. Reports for this error are handled as severity 3.


© 2026 Calderwick, Inc. All rights reserved.
