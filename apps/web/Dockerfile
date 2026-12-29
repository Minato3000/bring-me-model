# Build context is the repository root: docker compose -f apps/web/compose.yaml up -d --build
FROM node:24-slim@sha256:57701ab7c5e907b8a28c043c4ae5dad66156fc2016bc05602f07d688cf2c0202 AS build
WORKDIR /src
COPY . .
RUN npm ci --no-audit --no-fund -w @bring-me-model/core -w @bring-me-model/web \
 && npm run build -w @bring-me-model/core \
 && npm run build -w @bring-me-model/web

FROM nginxinc/nginx-unprivileged:stable-alpine@sha256:f5116ed4606f3eb015dd4a8e28cb9b351476dc0ad4bc6e9f93b19cec130cdf03
COPY apps/web/nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /src/apps/web/dist /usr/share/nginx/html
