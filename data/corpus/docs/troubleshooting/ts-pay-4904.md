---
title: "PAY-4904: The currency ledger was changed by someone else"
category: Troubleshooting
last_updated: 2026-04-13
---

# PAY-4904: The currency ledger was changed by someone else

Calderwick Pay shows error PAY-4904 when you create, edit or delete a currency ledger.

## Symptoms

The change to the currency ledger is not saved and Calderwick Pay shows the message PAY-4904: The currency ledger was changed by someone else.

## Cause

Another person saved the same currency ledger while you were editing it. To prevent lost work, a currency ledger is locked for 10 minutes after each save.

## Resolution

1. Copy your unsaved changes somewhere safe.
2. Reload the page to load the latest version of the currency ledger.
3. Wait 10 minutes, or ask the other editor to finish.
4. Apply your changes again and select **Save**.

## If the problem continues

Contact support at support@calderwick.example and include the error code PAY-4904, your workspace URL and the time the error appeared. Reports for this error are handled as severity 3.

## Applies to

- Product: Calderwick Pay
- Plans: the Business plan and higher
- Setting: Pay > Currencies

---

Was this article helpful? [Yes](https://help.calderwick.example/feedback?v=yes) | [No](https://help.calderwick.example/feedback?v=no)
