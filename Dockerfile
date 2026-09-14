# unoEngine benchmark submission image (CPU, standard library only).
FROM python:3.11-slim

WORKDIR /app

COPY src/ ./src/
COPY submission.json ./

# No third-party dependencies: the benchmark uses the standard library only.

RUN useradd -m -u 65532 appuser && chown -R appuser:appuser /app
USER 65532:65532

# The organizer overrides the command with submission.json's entrypoint.
CMD ["python", "src/benchmark_agent.py"]
