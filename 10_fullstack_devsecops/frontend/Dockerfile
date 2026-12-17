FROM node:22-alpine AS build
WORKDIR /web
COPY package*.json ./
RUN npm ci --ignore-scripts --no-audit
COPY app.js *.cjs ./
RUN node test.cjs && node build.cjs && node --check bundle.js
FROM nginxinc/nginx-unprivileged:1.28-alpine
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY index.html styles.css /usr/share/nginx/html/
COPY --from=build /web/bundle.js /usr/share/nginx/html/
USER 101:101
HEALTHCHECK --interval=20s --timeout=5s CMD wget -q -O /dev/null http://127.0.0.1:8080/ || exit 1
ENTRYPOINT ["nginx","-g","daemon off;"]
