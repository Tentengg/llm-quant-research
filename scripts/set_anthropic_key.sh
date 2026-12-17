#!/usr/bin/env bash
# 安全写入 Anthropic API Key：输入不回显，直接追加到项目 .env，不经过任何聊天记录。
set -euo pipefail
ENV_FILE="$(cd "$(dirname "$0")/.." && pwd)/.env"

echo "在 console.anthropic.com → API Keys → Create Key，复制以 sk-ant- 开头的 Key"
printf "粘贴 Anthropic API Key 后按回车（输入不会显示）: "
read -rs KEY; echo
if [ -z "$KEY" ]; then echo "输入为空，没有写入。请重新运行。"; exit 1; fi
printf 'ANTHROPIC_API_KEY=%s\n' "$KEY" >> "$ENV_FILE"
unset KEY
echo "✅ 已写入 $ENV_FILE（内容未显示）"
