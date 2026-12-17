# P8 模拟盘调度器镜像：python 3.13 + uv，依赖按 uv.lock 精确安装。
# 构建：docker compose build      运行：docker compose up -d      日志：docker compose logs -f
FROM python:3.13-slim

# uv 官方镜像里的静态二进制
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    UV_PYTHON_DOWNLOADS=never \
    TZ=America/New_York

# libgomp1：lightgbm 运行时需要；tzdata：美东时区；procps：健康检查用 pgrep
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 tzdata ca-certificates procps \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 先只装依赖（利用 Docker 层缓存），再拷代码
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY quant ./quant
COPY config ./config
RUN uv sync --frozen --no-dev

# data/ logs/ reports/ 由 docker-compose 挂载；密钥由 env_file 注入，不进镜像
RUN mkdir -p /app/data /app/logs /app/reports
VOLUME ["/app/data", "/app/logs", "/app/reports"]

CMD ["uv", "run", "--no-sync", "python", "-m", "quant.live.scheduler", "--run"]
