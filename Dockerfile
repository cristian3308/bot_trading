# Use official stable Python slim image
FROM python:3.10-slim

# Set working directory inside container
WORKDIR /app

# Copy requirements list first to cache layer
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code files
COPY . .

# Set environment variables
ENV PYTHONUNBUFFERED=1

# Command to execute end-to-end backtest pipeline by default
ENTRYPOINT ["python", "main.py"]
CMD ["--period", "60d", "--interval", "1h", "--epochs", "15"]
