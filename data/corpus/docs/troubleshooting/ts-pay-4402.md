---
title: "PAY-4402: The payment reminder could not be saved"
category: Troubleshooting
last_updated: 2026-01-10
---

# PAY-4402: The payment reminder could not be saved

Calderwick Pay shows error PAY-4402 when you create, edit or delete a payment reminder.

## Symptoms

The change to the payment reminder is not saved and Calderwick Pay shows the message PAY-4402: The payment reminder could not be saved.

## Cause

The **Reminder name** is empty or longer than 255 characters, or **Days after due date** contains a value that is not allowed.

## Resolution

1. Shorten the **Reminder name** to 255 characters or fewer.
2. Check that **Days after due date** is filled in and uses a value from the list.
3. Select **Save** again.

## If the problem continues

Contact support at support@calderwick.example and include the error code PAY-4402, your workspace URL and the time the error appeared. Reports for this error are handled as severity 3.

## Applies to

- Product: Calderwick Pay
- Plans: the Starter plan and higher
- Setting: Pay > Reminders

---

Was this article helpful? [Yes](https://help.calderwick.example/feedback?v=yes) | [No](https://help.calderwick.example/feedback?v=no)
