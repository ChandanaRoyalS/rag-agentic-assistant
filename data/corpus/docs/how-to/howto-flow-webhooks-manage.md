# Edit, pause or delete a webhook in Calderwick Flow


*Last updated: 2026-07-01*  


This article explains how to change, pause and remove webhooks in Calderwick Flow, and what happens to a webhook after it is deleted.


## Edit a webhook


1. Open **Flow > Webhooks**.
2. Select the webhook you want to change.
3. Update **Endpoint URL**, **Events** or **Signing secret**.
4. Select **Save**.


Edits apply to new activity only. Work that already used the webhook is not changed.


## Pause a webhook


Open the webhook and turn off **Active**. A paused webhook keeps its settings and still counts toward your plan limit.


## Delete a webhook


1. Open **Flow > Webhooks**.
2. Select the menu next to the webhook and choose **Delete**.
3. Confirm the deletion.


A deleted webhook stops counting toward your limit immediately. It can be restored from **Flow > Webhooks > Deleted** for 7 days, after which it is removed permanently.


> **Note:** Only the Admin role or higher can delete webhooks. Every change is recorded in the audit log.


© 2026 Calderwick, Inc. All rights reserved.
