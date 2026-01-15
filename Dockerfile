FROM pytorch/pytorch:2.1.0-cuda12.1-cudnn8-devel

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install -r requirements.txt

# Copy proto files first
COPY src/grpc/proto/ /app/src/grpc/proto/

# Build proto files
COPY src/grpc/build/ /app/src/grpc/build/
# RUN mkdir -p /app/src/grpc/build
WORKDIR /app/src/grpc/proto
# RUN python -m grpc_tools.protoc \
#     --proto_path=. \
#     --python_out=../build/ \
#     --grpc_python_out=../build/ \
#     risk-infra.proto
# Fix import statements to use relative imports
RUN sed -i 's/^import risk_infra_pb2/from . import risk_infra_pb2/g' ../build/risk_infra_pb2_grpc.py

WORKDIR /app

# Copy remaining application code
COPY src/ /app/src/

# Expose gRPC port
EXPOSE 49094

# Run the application
CMD ["python", "-m", "src.main"]
