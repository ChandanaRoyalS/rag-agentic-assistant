# INS-4202: Scheduled report limit reached


*Last updated: 2026-09-03*  


Calderwick Insights shows error INS-4202 when you try to create a new scheduled report.


## Symptoms


Saving a new scheduled report fails with the message INS-4202: Scheduled report limit reached.


## Cause


The workspace already has the maximum number of scheduled reports allowed by its plan.


| Plan | Maximum scheduled reports |
| --- | --- |
| Starter | Not available |
| Team | 10 |
| Business | 40 |
| Enterprise | 200 |


## Resolution


- Delete scheduled reports you no longer use. A deleted scheduled report stops counting toward the limit immediately.
- Upgrade the workspace plan under **Settings > Billing > Plan**. The higher limit applies as soon as the upgrade is confirmed.
- On the Enterprise plan, ask your account manager for a higher limit. Requests are reviewed within 3 business days.


> **Note:** Existing scheduled reports keep working while you are at the limit.


## If the problem continues


Contact support at support@calderwick.example and include the error code INS-4202, your workspace URL and the time the error appeared. Reports for this error are handled as severity 3.


© 2026 Calderwick, Inc. All rights reserved.
