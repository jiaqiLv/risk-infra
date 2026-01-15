from src.config import get_settings
from src.grpc.server import server as grpc_server
from src.utils.logging import get_logger,setup_logging
import signal
import sys


setup_logging()
logger = get_logger(__name__)
settings = get_settings()


class RiskInfraApp:
    """Main application class for Risk Infrastructure."""

    def __init__(self):
        """Initialize the application."""
        self.grpc_port = settings.grpc_port
        self.max_workers = settings.grpc_max_workers
        self.server = grpc_server(
            grpc_port=self.grpc_port,
            max_workers=self.max_workers
        )

    def start(self):
        """Start the gRPC server."""
        try:
            self.server.start()
            logger.info(f"gRPC server started on port {self.grpc_port}")
            self.server.wait_for_termination()
        except Exception as e:
            logger.exception("Failed to start gRPC server", error=str(e))
            raise
    
    def stop(self):
        """Stop the gRPC server."""
        if self.server:
            self.server.stop(grace=5)
        logger.info("gRPC server stopped")
    
    def wait(self):
        """Wait for the gRPC server to terminate."""
        if self.server:
            self.server.wait_for_termination()

def main() -> int:
    """Main entry point for the Risk Infrastructure application."""
    app = RiskInfraApp()

    def signal_handler(signum, frame):
        logger.info(f"Received signal {signum}, shutting down gracefully...")
        app.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    try:
        app.start()
        return 0
    except Exception as e:
        logger.exception("Application terminated with an error", error=str(e))
        app.stop()
        return 1

if __name__ == "__main__":
    sys.exit(main())