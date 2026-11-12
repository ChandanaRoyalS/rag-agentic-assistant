---
title: "Webhook deliveries are failing"
category: Troubleshooting
last_updated: 2026-10-14
---

# Webhook deliveries are failing

The receiving system stops getting events.

## Symptoms

The receiving system stops getting events.

## Cause

Your endpoint did not answer within 10 seconds or returned an error. A delivery is retried 5 times over 24 hours. A webhook is turned off after 3 days of failures in a row.

## Resolution

1. Check that the endpoint answers with a 2xx status within 10 seconds.
2. Open the webhook and select **Redeliver** for failed events.
3. Turn the webhook back on after the endpoint is fixed.

## If the problem continues

Contact support at support@calderwick.example with your workspace URL and a description of what you tried.

---

Was this article helpful? [Yes](https://help.calderwick.example/feedback?v=yes) | [No](https://help.calderwick.example/feedback?v=no)
