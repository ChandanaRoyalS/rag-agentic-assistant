[Help Center](https://help.calderwick.example) > Insights > Troubleshooting

INS-4503: The data source timed out
===================================

Calderwick Insights shows error INS-4503 when you create, edit or delete a data source.

Symptoms
--------

The change to the data source is not saved and Calderwick Insights shows the message INS-4503: The data source timed out.

Cause
-----

The operation did not finish within 90 seconds. Calderwick Insights retries automatically 3 times, 1 minute apart, before it reports this error.

Resolution
----------

1) Check https://help.calderwick.example/status for an open incident.
2) If the data source handles a large amount of data, split it into smaller parts.
3) Wait 10 minutes and try again.

If the problem continues
------------------------

Contact support at support@calderwick.example and include the error code INS-4503, your workspace URL and the time the error appeared. Reports for this error are handled as severity 2.

Applies to
----------

* Product: Calderwick Insights
* Plans: the Starter plan and higher
* Setting: Insights > Sources

_Last updated on 2026-05-28_
