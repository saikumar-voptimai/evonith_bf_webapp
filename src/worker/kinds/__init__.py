"""Worker implementations of the job kinds in ``services.jobs.CATALOG``; importing this package registers them."""

from worker.kinds import (  # noqa: F401
    calibration,
    fm_feedback,
    fm_tasks,
    forecasts,
    forge,
    learn,
    optimiser,
    reports,
    shift,
    strata,
    system,
    trace,
    twin,
    whatif,
)
