from src.grpc.build import risk_infra_pb2
from src.utils.logging import get_logger


class ValidationError(Exception):
    """Custom exception for validation errors."""
    def __init__(self, message: str, field: str | None = None):
        super().__init__(message)
        self.message = message
        self.field = field


def validate_inference_request(request: risk_infra_pb2.InferenceRequest) -> None:
    """Validate InferenceRequest message.

    Args:
        request: InferenceRequest message to validate

    Raises:
        ValidationError: If validation fails
    """
    # TODO: Implement validation logic
    pass