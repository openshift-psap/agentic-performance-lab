FROM python:3.12-slim

COPY execute_backend_request.py /usr/local/lib/trace-replay/execute_backend_request.py

ENV PYTHONDONTWRITEBYTECODE=1
