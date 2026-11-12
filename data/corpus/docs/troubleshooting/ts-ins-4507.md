[Help Center](https://help.calderwick.example) > Insights > Troubleshooting

INS-4507: The embedded view timed out
=====================================

Calderwick Insights shows error INS-4507 when you create, edit or delete an embedded view.

Symptoms
--------

The change to the embedded view is not saved and Calderwick Insights shows the message INS-4507: The embedded view timed out.

Cause
-----

The operation did not finish within 60 seconds. Calderwick Insights retries automatically 3 times, 1 minute apart, before it reports this error.

Resolution
----------

1) Check https://help.calderwick.example/status for an open incident.
2) If the embedded view handles a large amount of data, split it into smaller parts.
3) Wait 10 minutes and try again.

If the problem continues
------------------------

Contact support at support@calderwick.example and include the error code INS-4507, your workspace URL and the time the error appeared. Reports for this error are handled as severity 2.

Applies to
----------

* Product: Calderwick Insights
* Plans: the Business plan and higher
* Setting: Insights > Embeds

_Last updated on 2026-01-17_
