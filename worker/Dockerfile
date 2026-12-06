FROM python:3.11.11-slim

COPY runner.py /opt/emg-worker/runner.py
WORKDIR /tmp
USER 65534:65534
ENTRYPOINT ["python", "-I", "-u", "/opt/emg-worker/runner.py"]
