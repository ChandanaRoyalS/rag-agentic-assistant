---
title: "VLT-4305: You do not have permission to manage signature requests"
category: Troubleshooting
last_updated: 2026-02-24
---

# VLT-4305: You do not have permission to manage signature requests

Calderwick Vault shows error VLT-4305 when you create, edit or delete a signature request.

## Symptoms

The change to the signature request is not saved and Calderwick Vault shows the message VLT-4305: You do not have permission to manage signature requests.

## Cause

Your account does not have the Member role, which is required to manage signature requests. The error can also appear shortly after a role change, because role changes take up to 15 minutes to apply.

## Resolution

1. Ask a workspace Owner to open **Settings > Members > Roles**.
2. Have them assign you the **Member** role.
3. Wait up to 15 minutes, then sign out and sign in again.
4. Try the change again.

## If the problem continues

Contact support at support@calderwick.example and include the error code VLT-4305, your workspace URL and the time the error appeared. Reports for this error are handled as severity 3.

## Applies to

- Product: Calderwick Vault
- Plans: the Team plan and higher
- Setting: Vault > Signatures

---

Was this article helpful? [Yes](https://help.calderwick.example/feedback?v=yes) | [No](https://help.calderwick.example/feedback?v=no)
