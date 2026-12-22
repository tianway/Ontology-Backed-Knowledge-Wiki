FROM node:22-alpine AS web-build
WORKDIR /ui
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM nginx:1.27-alpine AS frontend
COPY --from=web-build /ui/dist/ /usr/share/nginx/html/
RUN printf '%s\n' \
  'server {' \
  '  listen 80;' \
  '  root /usr/share/nginx/html;' \
  '  index index.html;' \
  '  location /api/ { proxy_pass http://api:8000/api/; proxy_set_header Host $host; proxy_set_header Authorization $http_authorization; }' \
  '  location = /health { proxy_pass http://api:8000/health; }' \
  '  location / { try_files $uri $uri/ /index.html; }' \
  '}' > /etc/nginx/conf.d/default.conf

FROM python:3.12-slim AS api
WORKDIR /app
COPY requirements.txt ./
ARG PIP_INDEX_URL=https://pypi.org/simple
RUN pip install --no-cache-dir --index-url "$PIP_INDEX_URL" -r requirements.txt
COPY src/ ./src/
ENV PYTHONPATH=/app/src
EXPOSE 8000
CMD ["python", "-m", "backend"]
