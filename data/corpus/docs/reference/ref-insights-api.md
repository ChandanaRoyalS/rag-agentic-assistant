---
title: "Calderwick Insights API rate limits"
category: Reference
last_updated: 2026-08-25
---

# Calderwick Insights API rate limits

Request limits, pagination and authentication for the Calderwick Insights API.

## Base URL

All requests go to https://api.calderwick.example/insights/v2.

## Rate limits

| Plan | Requests per minute | Burst in 10 seconds |
| --- | --- | --- |
| Starter | 50 | 12 |
| Team | 250 | 62 |
| Business | 1,000 | 250 |
| Enterprise | 5,000 | 1,250 |

Limits apply per workspace. When a limit is exceeded the API answers HTTP 429 with a Retry-After header. Limits reset every 60 seconds.

## Pagination

List endpoints return 25 items by default and at most 100 items per page.

## Authentication

Send an API key as a bearer token. Access tokens issued through OAuth expire after 60 minutes; refresh tokens expire after 30 days.

---

Was this article helpful? [Yes](https://help.calderwick.example/feedback?v=yes) | [No](https://help.calderwick.example/feedback?v=no)
