"""Validate historical inference requests."""

from datetime import date
import re

import pandas as pd

from pipeline.config import (
    FEATURE_DATA_DIR,
    RISK_INVENTORY_PATH,
    TEST_START_DATE,
    TEST_END_DATE,
)

from pipeline.contracts import PipelineRequest


def validate_request(request):
    """Validate request types, identifiers and date boundaries."""

    if not isinstance(request, PipelineRequest):
        raise TypeError(
            "Request must be a PipelineRequest instance."
        )

    identifiers = {
        "site_id": request.site_id,
        "building_id": request.building_id,
    }

    for name, value in identifiers.items():

        if not isinstance(value, str):
            raise TypeError(
                f"{name} must be a string."
            )

        if not value or value != value.strip():
            raise ValueError(
                f"Invalid {name}: empty or surrounding whitespace."
            )

        if not re.fullmatch(r"[A-Za-z0-9_-]+", value):
            raise ValueError(
                f"Invalid identifier format: {name}."
            )

    for name, value in {
        "start_date": request.start_date,
        "end_date": request.end_date,
    }.items():

        if type(value) is not date:
            raise TypeError(
                f"{name} must be a datetime.date instance."
            )

    if request.start_date > request.end_date:
        raise ValueError(
            "Start date must not exceed end date."
        )

    if (
        request.start_date < TEST_START_DATE
        or request.end_date > TEST_END_DATE
    ):
        raise ValueError(
            "Requested dates are outside the historical test period."
        )

    return request


def validate_building_identity(request):
    """Validate site and building against the historical inventory."""

    validate_request(request)

    inventory = pd.read_parquet(
        RISK_INVENTORY_PATH,
        columns=["site_id", "building_id"],
    )

    if inventory[["site_id", "building_id"]].isna().any().any():
        raise RuntimeError(
            "Missing identifiers in building inventory."
        )

    if inventory["building_id"].duplicated().any():
        raise RuntimeError(
            "Duplicate building identifiers in inventory."
        )

    if request.site_id not in inventory["site_id"].values:
        raise ValueError(
            f"Unknown site: {request.site_id}"
        )

    building = inventory.loc[
        inventory["building_id"].eq(request.building_id)
    ]

    if building.empty:
        raise ValueError(
            f"Unknown building: {request.building_id}"
        )

    registered_site = building["site_id"].iloc[0]

    if registered_site != request.site_id:
        raise ValueError(
            "Building does not belong to the requested site."
        )

    feature_path = (
        FEATURE_DATA_DIR
        / f"{request.site_id}.parquet"
    )

    if not feature_path.is_file():
        raise FileNotFoundError(
            f"Historical feature data unavailable: {request.site_id}"
        )

    return {
        "site_id": request.site_id,
        "building_id": request.building_id,
        "feature_path": feature_path,
        "identity_validated": True,
    }
