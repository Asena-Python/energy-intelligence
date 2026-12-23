"""Protect historical Version 1 MLOps operations."""

from mlops.mlflow_config import REGISTERED_MODEL_NAME


def ensure_legacy_v1_workflow(client, operation):
    """Prevent legacy operations after registry evolution."""

    versions = client.search_model_versions(
        f"name = '{REGISTERED_MODEL_NAME}'"
    )

    version_numbers = {
        str(version.version)
        for version in versions
    }

    if version_numbers - {"1"}:

        raise RuntimeError(
            f"Legacy Version 1 operation blocked: {operation}. "
            "The registry contains newer model versions. "
            "Use the current registry workflow instead. "
            "Historical records must remain unchanged."
        )

    if version_numbers == {"1"}:

        version = client.get_model_version(
            REGISTERED_MODEL_NAME,
            "1",
        )

        if version.tags.get("lifecycle_status") == "Superseded":

            raise RuntimeError(
                f"Legacy Version 1 operation blocked: {operation}. "
                "Registry Version 1 has been superseded."
            )

    return True
