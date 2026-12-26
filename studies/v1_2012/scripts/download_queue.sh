#!/bin/bash
# Run the remaining free-data downloads one set after another, so that the shared disk is not overloaded
# (18 parallel streams on 2026-11-11 made /wd/users unusably slow). Bybit perpetuals run alongside (4 streams).
#   setsid nohup scripts/download_queue.sh >> logs/download_queue.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
echo "$(date '+%F %T') queue start"
scripts/download_crypto.sh bybit SOLUSDT BTCUSDT ETHUSDT >> logs/crypto_download.log 2>&1 &
while pgrep -u "$USER" -f "scripts/download_itch.sh" > /dev/null; do sleep 60; done
echo "$(date '+%F %T') nasdaq finished; tardis"
scripts/download_crypto.sh tardis >> logs/crypto_download.log 2>&1
echo "$(date '+%F %T') bx/psx"
scripts/download_misc.sh bxpsx >> logs/misc_download.log 2>&1
echo "$(date '+%F %T') okx"
scripts/download_crypto2.sh okx BTC-USDT ETH-USDT SOL-USDT >> logs/crypto2_download.log 2>&1
wait
echo "$(date '+%F %T') bybit perpetuals finished; bybit spot"
scripts/download_crypto2.sh bybitspot BTCUSDT ETHUSDT SOLUSDT >> logs/crypto2_download.log 2>&1
echo "$(date '+%F %T') DOWNLOAD_QUEUE_DONE"
