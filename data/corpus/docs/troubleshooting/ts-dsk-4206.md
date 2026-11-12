# DSK-4206: Ticket tag limit reached


*Last updated: 2026-02-19*  


Calderwick Desk shows error DSK-4206 when you try to create a new ticket tag.


## Symptoms


Saving a new ticket tag fails with the message DSK-4206: Ticket tag limit reached.


## Cause


The workspace already has the maximum number of ticket tags allowed by its plan.


| Plan | Maximum ticket tags |
| --- | --- |
| Starter | 50 |
| Team | 250 |
| Business | 1,000 |
| Enterprise | 5,000 |


## Resolution


- Delete ticket tags you no longer use. A deleted ticket tag stops counting toward the limit immediately.
- Upgrade the workspace plan under **Settings > Billing > Plan**. The higher limit applies as soon as the upgrade is confirmed.
- On the Enterprise plan, ask your account manager for a higher limit. Requests are reviewed within 3 business days.


> **Note:** Existing ticket tags keep working while you are at the limit.


## If the problem continues


Contact support at support@calderwick.example and include the error code DSK-4206, your workspace URL and the time the error appeared. Reports for this error are handled as severity 3.


© 2026 Calderwick, Inc. All rights reserved.
