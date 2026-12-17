#!/usr/bin/env bash
# 安全写入 Alpaca 模拟盘 API Key：输入不回显，直接追加到项目 .env，不经过任何聊天记录。
set -euo pipefail
ENV_FILE="$(cd "$(dirname "$0")/.." && pwd)/.env"

echo "在 Alpaca 控制台：切到 Paper Trading → API Keys → Generate New Keys"
printf "粘贴 Key ID 后按回车（输入不会显示）: "
read -rs KEY_ID; echo
printf "粘贴 Secret Key 后按回车（输入不会显示）: "
read -rs SECRET; echo

if [ -z "$KEY_ID" ] || [ -z "$SECRET" ]; then
  echo "有一项为空，没有写入。请重新运行。"; exit 1
fi
printf 'ALPACA_API_KEY=%s\nALPACA_SECRET_KEY=%s\nALPACA_PAPER=true\n' "$KEY_ID" "$SECRET" >> "$ENV_FILE"
unset KEY_ID SECRET
echo "✅ 已写入 $ENV_FILE（内容未显示）"
