FROM node:22-alpine AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci
COPY . .
ARG VITE_BACKEND_WS_URL
ENV VITE_BACKEND_WS_URL=${VITE_BACKEND_WS_URL}
RUN npx vite build

FROM nginx:1.27-alpine
RUN apk add --no-cache openssl
COPY web/nginx.conf /etc/nginx/conf.d/default.conf
COPY web/auth.sh /docker-entrypoint.d/40-miku-auth.sh
RUN chmod +x /docker-entrypoint.d/40-miku-auth.sh && mkdir -p /etc/nginx/miku
COPY --from=build /app/dist /usr/share/nginx/html
EXPOSE 8080
