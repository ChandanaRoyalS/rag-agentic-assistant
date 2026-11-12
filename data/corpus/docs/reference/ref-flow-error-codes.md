---
title: "Calderwick Flow error codes"
category: Reference
last_updated: 2026-07-08
---

# Calderwick Flow error codes

Every error code Calderwick Flow can show, with its meaning.

## How to read a code

Codes start with FLW. Codes in the 4200 range mean a plan limit was reached, 4300 a missing permission, 4400 invalid input, 4500 a timeout and 4900 an editing conflict.

## Codes

| Code | Meaning | Type |
| --- | --- | --- |
| FLW-4201 | Recipe limit reached | Plan limit |
| FLW-4301 | Problem saving a recipe | Permission |
| FLW-4202 | Scheduled run limit reached | Plan limit |
| FLW-4402 | Problem saving a scheduled run | Validation |
| FLW-4203 | Webhook limit reached | Plan limit |
| FLW-4503 | Problem saving a webhook | Timeout |
| FLW-4204 | Custom connector limit reached | Plan limit |
| FLW-4904 | Problem saving a custom connector | Conflict |
| FLW-4205 | Approval step limit reached | Plan limit |
| FLW-4305 | Problem saving an approval step | Permission |
| FLW-4206 | Environment variable limit reached | Plan limit |
| FLW-4406 | Problem saving an environment variable | Validation |
| FLW-4207 | Branch limit reached | Plan limit |
| FLW-4507 | Problem saving a branch | Timeout |
| FLW-4208 | Recipe folder limit reached | Plan limit |
| FLW-4908 | Problem saving a recipe folder | Conflict |

---

Was this article helpful? [Yes](https://help.calderwick.example/feedback?v=yes) | [No](https://help.calderwick.example/feedback?v=no)
