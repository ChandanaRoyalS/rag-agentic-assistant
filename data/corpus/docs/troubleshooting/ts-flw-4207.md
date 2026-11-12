# FLW-4207: Branch limit reached


*Last updated: 2026-06-12*  


Calderwick Flow shows error FLW-4207 when you try to create a new branch.


## Symptoms


Saving a new branch fails with the message FLW-4207: Branch limit reached.


## Cause


The workspace already has the maximum number of branches allowed by its plan.


| Plan | Maximum branches |
| --- | --- |
| Starter | Not available |
| Team | 5 |
| Business | 20 |
| Enterprise | 100 |


## Resolution


- Delete branches you no longer use. A deleted branch stops counting toward the limit immediately.
- Upgrade the workspace plan under **Settings > Billing > Plan**. The higher limit applies as soon as the upgrade is confirmed.
- On the Enterprise plan, ask your account manager for a higher limit. Requests are reviewed within 3 business days.


> **Note:** Existing branches keep working while you are at the limit.


## If the problem continues


Contact support at support@calderwick.example and include the error code FLW-4207, your workspace URL and the time the error appeared. Reports for this error are handled as severity 3.


© 2026 Calderwick, Inc. All rights reserved.
