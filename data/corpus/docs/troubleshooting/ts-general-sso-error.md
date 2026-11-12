---
title: "Single sign-on fails with a SAML error"
category: Troubleshooting
last_updated: 2026-07-24
---

# Single sign-on fails with a SAML error

After signing in at your identity provider you are returned to an error page.

## Symptoms

After signing in at your identity provider you are returned to an error page.

## Cause

The SAML response was rejected. The usual reasons are an expired certificate or a clock difference of more than 5 minutes between the two systems.

## Resolution

1. Check the certificate expiry date in your identity provider.
2. Upload the new metadata under **Settings > Security > Single sign-on**.
3. Make sure the identity provider clock is synchronized.

## If the problem continues

Contact support at support@calderwick.example with your workspace URL and a description of what you tried.

---

Was this article helpful? [Yes](https://help.calderwick.example/feedback?v=yes) | [No](https://help.calderwick.example/feedback?v=no)
