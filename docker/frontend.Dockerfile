# 前端构建镜像（risk-master-rebuild 的 frontend 服务使用本镜像构建）。
# 构建阶段使用锁定 Node 版本生成静态产物，运行阶段只保留 Nginx 与静态文件。
FROM public.ecr.aws/docker/library/node:22-alpine AS builder

WORKDIR /app

COPY frontend/package.json frontend/package-lock.json ./
# 国内网络直连 npm 官方源不稳定，改用 npmmirror 镜像并放宽超时/重试。
RUN printf 'registry=https://registry.npmmirror.com\nreplace-registry-host=always\nfetch-retries=5\nfetch-timeout=120000\n' > .npmrc
RUN npm ci --no-audit --no-fund

COPY frontend/ ./
RUN npm run build

FROM public.ecr.aws/docker/library/nginx:1.27-alpine AS runtime

COPY docker/nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=builder /app/dist/ /usr/share/nginx/html/

EXPOSE 80

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD wget -q --tries=1 --spider http://127.0.0.1/healthz || exit 1

CMD ["nginx", "-g", "daemon off;"]
