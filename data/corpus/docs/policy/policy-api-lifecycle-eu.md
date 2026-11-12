---
title: "API versioning and deprecation policy (European Union)"
category: Policies
last_updated: 2025-10-01
---

# API versioning and deprecation policy (European Union)

This policy applies to customers in the European Union. It took effect on 2025-10-01.

## Versions

The current API version is v2. Version v1 was retired on 2026-06-30 and now answers HTTP 410.

## Deprecation notice

We give at least 12 months notice before retiring an API version or removing an endpoint. Notices are emailed to Admins and published in the changelog.

## Regional endpoint

Integrations for workspaces in the European Union should call https://eu-central.api.calderwick.example, which keeps requests inside the region.

## What counts as a breaking change

- Removing or renaming a field.
- Changing the type of a field.
- Making an optional parameter required.

> **Note:** Adding new fields or endpoints is not a breaking change.

## Questions

Questions about this policy can be sent to policies@calderwick.example.

---

Was this article helpful? [Yes](https://help.calderwick.example/feedback?v=yes) | [No](https://help.calderwick.example/feedback?v=no)
