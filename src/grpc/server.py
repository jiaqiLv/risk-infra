from src.grpc.build import risk_infra_pb2,risk_infra_pb2_grpc
from src.utils.logging import get_logger
from src.utils.time import current_time_ms, elapsed_ms
from src.utils.validation import validate_inference_request, ValidationError
from src.model.registry import get_registry
import grpc
from concurrent import futures

logger = get_logger(__name__)

class RiskInfraServicer(risk_infra_pb2_grpc.RiskInfraService):
    """gRPC servicer for Risk Infrastructure."""

    def __init__(self):
        """Initialize the servicer."""
        self.registry = get_registry()
        self.logger = logger

    def Inference(self, request: risk_infra_pb2.InferenceRequest, context: grpc.ServicerContext
                  ) -> risk_infra_pb2.InferenceResponse:
        start_ms = current_time_ms()
        logger.info("Received Inference request")
        try:
            # Validate request
            validate_inference_request(request)
            # Perform inference
            decision = self.registry.inference(request=request)
            # Calculate latency
            latency_ms = elapsed_ms(start_ms)
            response = risk_infra_pb2.InferenceResponse(
                request_id=request.request_id,
                response_timestamp_ms=current_time_ms(),
                model_name=request.model_name,
                model_version=request.model_version,
                feature_version=request.feature_version,
                decision=decision,
                details={
                    "latency_ms": latency_ms
                }
            )
            self.logger.info(
                "Inference request processed",
                request_id=request.request_id,
                latency_ms=latency_ms
            )
            return response
        except ValidationError as ve:
            self.logger.exception(
                "Validation error during Inference",
                request_id=request.request_id,
                error=str(ve)
                )
            context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
            context.set_details(ve.message)
            return risk_infra_pb2.InferenceResponse()

def server(
        grpc_port: int,
        max_workers: int = 10
) -> grpc.Server:
    thread_pool = futures.ThreadPoolExecutor(max_workers=max_workers)
    server = grpc.server(thread_pool)
    servicer = RiskInfraServicer()
    risk_infra_pb2_grpc.add_RiskInfraServiceServicer_to_server(servicer=servicer, server=server)
    server.add_insecure_port(f"[::]:{grpc_port}")
    logger.info(f"gRPC server started on port {grpc_port} with max_workers={max_workers}")
    return server