# INS-4206: Export job limit reached


*Last updated: 2026-01-21*  


Calderwick Insights shows error INS-4206 when you try to create a new export job.


## Symptoms


Saving a new export job fails with the message INS-4206: Export job limit reached.


## Cause


The workspace already has the maximum number of export jobs allowed by its plan.


| Plan | Maximum export jobs |
| --- | --- |
| Starter | 5 |
| Team | 25 |
| Business | 100 |
| Enterprise | 500 |


## Resolution


- Delete export jobs you no longer use. A deleted export job stops counting toward the limit immediately.
- Upgrade the workspace plan under **Settings > Billing > Plan**. The higher limit applies as soon as the upgrade is confirmed.
- On the Enterprise plan, ask your account manager for a higher limit. Requests are reviewed within 3 business days.


> **Note:** Existing export jobs keep working while you are at the limit.


## If the problem continues


Contact support at support@calderwick.example and include the error code INS-4206, your workspace URL and the time the error appeared. Reports for this error are handled as severity 3.


© 2026 Calderwick, Inc. All rights reserved.
