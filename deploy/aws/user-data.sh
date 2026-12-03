#!/bin/bash
# EC2 user data (Amazon Linux 2023): runs once, as root, on the first boot.
# Installs Docker + the compose plugin, writes the production compose file, and loads the app settings from
# SSM Parameter Store into /opt/status-assistant/.env. The instance role gives the permissions: no keys here.
# The first deploy from GitHub Actions sets IMAGE in .env and starts the stack.
set -euo pipefail

REGION=$(ec2-metadata --availability-zone | awk '{print $2}' | sed 's/[a-z]$//')
APP_DIR=/opt/status-assistant
COMPOSE_VERSION=v2.29.7

dnf install -y docker jq
systemctl enable --now docker
mkdir -p /usr/local/lib/docker/cli-plugins
curl -fsSL "https://github.com/docker/compose/releases/download/${COMPOSE_VERSION}/docker-compose-linux-$(uname -m)" \
  -o /usr/local/lib/docker/cli-plugins/docker-compose
chmod +x /usr/local/lib/docker/cli-plugins/docker-compose

mkdir -p "$APP_DIR"
cd "$APP_DIR"

# App settings live in Parameter Store under /status-assistant/ (e.g. /status-assistant/SESSION_SECRET).
aws ssm get-parameters-by-path --region "$REGION" --path /status-assistant --with-decryption \
  --query 'Parameters[].[Name,Value]' --output text |
  while read -r name value; do echo "${name##*/}=${value}"; done > .env
chmod 600 .env

cat > docker-compose.yml <<COMPOSE
# Production stack: the same services as the repository's docker-compose.yml, plus CloudWatch logging.
services:
  db:
    image: pgvector/pgvector:pg16
    environment:
      POSTGRES_USER: app
      POSTGRES_PASSWORD: \${POSTGRES_PASSWORD}
      POSTGRES_DB: app
    volumes:
      - pgdata:/var/lib/postgresql/data
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U app"]
      interval: 2s
      retries: 20
    restart: unless-stopped

  api:
    image: \${IMAGE}
    env_file: .env
    environment:
      DATABASE_URL: postgresql+asyncpg://app:\${POSTGRES_PASSWORD}@db:5432/app
    ports:
      - "8000:8000"
    depends_on:
      db:
        condition: service_healthy
    restart: unless-stopped
    logging:
      driver: awslogs
      options:
        awslogs-region: ${REGION}
        awslogs-group: /status-assistant/api
        awslogs-stream: api

volumes:
  pgdata:
COMPOSE
