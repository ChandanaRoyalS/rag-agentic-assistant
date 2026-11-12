[Help Center](https://help.calderwick.example) > Desk > Troubleshooting

DSK-4507: The macro timed out
=============================

Calderwick Desk shows error DSK-4507 when you create, edit or delete a macro.

Symptoms
--------

The change to the macro is not saved and Calderwick Desk shows the message DSK-4507: The macro timed out.

Cause
-----

The operation did not finish within 45 seconds. Calderwick Desk retries automatically 5 times, 1 minute apart, before it reports this error.

Resolution
----------

1) Check https://help.calderwick.example/status for an open incident.
2) If the macro handles a large amount of data, split it into smaller parts.
3) Wait 10 minutes and try again.

If the problem continues
------------------------

Contact support at support@calderwick.example and include the error code DSK-4507, your workspace URL and the time the error appeared. Reports for this error are handled as severity 2.

Applies to
----------

* Product: Calderwick Desk
* Plans: the Team plan and higher
* Setting: Settings > Desk > Macros

_Last updated on 2026-04-10_
