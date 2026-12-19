FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
COPY docs ./docs
COPY data ./data
EXPOSE 8000
# ANTHROPIC_API_KEY is passed at run time: docker run -e ANTHROPIC_API_KEY -p 8000:8000 rag-claims
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
