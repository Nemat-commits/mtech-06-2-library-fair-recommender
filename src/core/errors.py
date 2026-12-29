"""Domain exceptions and standardized API error payloads."""

from __future__ import annotations

from typing import Any


class AppError(Exception):
    """Base application exception mapped to a structured HTTP response."""

    status_code: int = 400
    error_code: str = "APP_ERROR"

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def to_payload(self) -> dict[str, Any]:
        return {
            "error_code": self.error_code,
            "message": self.message,
            "details": self.details,
        }


class InfeasibleExposureConstraintError(AppError):
    """Raised whenever requested fairness exposure floors cannot be satisfied."""

    status_code = 422
    error_code = "INFEASIBLE_EXPOSURE_CONSTRAINT"


class ResourceNotFoundError(AppError):
    """Raised when a requested subject, book, model run, or artifact does not exist."""

    status_code = 404
    error_code = "RESOURCE_NOT_FOUND"


class ConflictError(AppError):
    """Raised on duplicate IDs or invalid precondition states."""

    status_code = 409
    error_code = "CONFLICT"


class ModelNotReadyError(AppError):
    """Raised when recommendations/projections are requested before training."""

    status_code = 503
    error_code = "MODEL_NOT_READY"


class InvalidRequestError(AppError):
    """Raised for invalid path parameters or unsafe filenames."""

    status_code = 400
    error_code = "INVALID_REQUEST"
