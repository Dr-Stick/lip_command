"""Recognise one clip: which command did the lips say?"""

import time
from pathlib import Path

from fastapi import APIRouter, UploadFile

from lipcmd import service
from lipcmd.api.deps import ConfigDep, LogDep, ModelDep, TrackerDep
from lipcmd.schemas import RecognitionOut

router = APIRouter(tags=["recognize"])


@router.post(
    "/recognize",
    response_model=RecognitionOut,
    responses={409: {"description": "No model yet"}, 413: {}, 415: {}, 422: {}},
)
def recognize(
    file: UploadFile,
    model: ModelDep,
    config: ConfigDep,
    tracker: TrackerDep,
    log: LogDep,
) -> RecognitionOut:
    # TODO Step 4: track_upload, service.recognize, time it, write one log line (no
    #   points), return RecognitionOut.
    raise NotImplementedError("TODO Step 4")
