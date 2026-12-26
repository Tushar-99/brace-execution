#!/bin/bash
#SBATCH -J brace_keep
#SBATCH -p week
#SBATCH -N 1
#SBATCH -c 4
#SBATCH -t 7-00:00:00
#SBATCH -o /wd/users/s24124/BRACE/logs/slurm_keep_%j.out
# Supervisor: keeps the data downloads and the conversion running and restarts whatever stops (logs/keepalive.log).
# Every 3 minutes it
#   - restarts the Nasdaq downloader until all 20 days are complete, and the crypto download queue until it is done
#     (never while an older copy is still alive: two writers on one file corrupt it);
#   - pauses the crypto streams while the shared disk is slow (a directory listing over 20 s) and resumes them after;
#   - resubmits the conversion job if it stopped before finishing;
#   - runs scripts/keepalive_hook.sh if present (stage restarts of the experiment pipeline);
#   - writes ALERT lines for failed or corrupt files and a status line every 15 minutes.
# scripts/keepalive_cron.sh (crontab, every 10 min) resubmits this job if it is not in the queue.
cd /wd/users/s24124/BRACE || exit 1
L=logs/keepalive.log
say() { echo "$(date '+%F %T') $*" >> $L; }
alive() { pgrep -u "$USER" -f "$1" > /dev/null; }
say "keepalive start on $(hostname -s) job $SLURM_JOB_ID"
paused=0; n=0; conv=0; last_alert=""
NEED="S121225-v50 S121125-v50 S121025-v50 S120925-v50 S120825-v50 S061226-v50 S112825-v50 itch50_05_18 itch50_05_15 S081321-v50 S071321-v50 01302020.NASDAQ 12302019.NASDAQ 10302019.NASDAQ S101819-v50 08302019.NASDAQ 07302019.NASDAQ 03272019.NASDAQ 01302019.NASDAQ"
while true; do
  miss=0; for f in $NEED; do grep -q " OK $f" logs/itch_download.log || miss=$((miss + 1)); done
  if [ $miss -gt 0 ] && ! alive "scripts/download_itch.sh" && ! alive "bash -c fetch_one" && ! alive "curl .*emi.nasdaq.com/ITCH/Nasdaq%20ITCH"; then
    say "RESTART nasdaq download ($miss files missing)"
    scripts/download_itch.sh >> logs/itch_download.log 2>&1 &
  fi
  if ! grep -q DOWNLOAD_QUEUE_DONE logs/download_queue.log 2>/dev/null && ! alive "scripts/download_queue.sh" \
     && ! alive "scripts/download_crypto" && ! alive "scripts/download_misc.sh bxpsx" && ! alive 'bash -c fetch \$0'; then
    say "RESTART download queue"
    scripts/download_queue.sh >> logs/download_queue.log 2>&1 &
  fi
  t0=$(date +%s); timeout 300 ls -la data/raw/bybit/orderbook/SOLUSDT > /dev/null 2>&1; lat=$(( $(date +%s) - t0 ))
  if [ $lat -gt 20 ] && [ $paused = 0 ]; then
    pkill -STOP -u "$USER" -f "curl .*(bycsi|bybit|tardis|okx)"; paused=1; say "PAUSE crypto streams: disk listing took ${lat}s"
  elif [ $paused = 1 ] && [ $lat -lt 5 ]; then
    pkill -CONT -u "$USER" -f "curl .*(bycsi|bybit|tardis|okx)"; paused=0; say "RESUME crypto streams"
  fi
  if ! grep -qs ITCH_CONVERT_DONE logs/slurm_itch_*.out && [ -z "$(squeue -u "$USER" -h -n brace_itch 2>/dev/null)" ] && [ $conv -lt 6 ]; then
    conv=$((conv + 1)); say "RESUBMIT conversion ($conv): $(sbatch scripts/itch_convert.sh 2>&1)"
  fi
  [ -f scripts/keepalive_hook.sh ] && bash scripts/keepalive_hook.sh >> $L 2>&1
  a="$(cat logs/itch_download.log logs/crypto_download.log logs/crypto2_download.log logs/misc_download.log logs/slurm_itch_*.out 2>/dev/null | grep -cE ' FAILED | CORRUPT ')"
  [ "$a" != "$last_alert" ] && [ "$a" != 0 ] && say "ALERT $a failed/corrupt lines in the download and conversion logs" && last_alert=$a
  if [ $((n % 5)) = 0 ]; then
    say "status nasdaq_missing=$miss converted_days=$(ls data/itch/lobster/_done_* 2>/dev/null | wc -l) bybit_files=$(ls data/raw/bybit/orderbook/*/ 2>/dev/null | grep -c zip) tardis_files=$(ls data/raw/tardis 2>/dev/null | grep -c incremental) okx_files=$(ls data/raw/okx/*/ 2>/dev/null | grep -c tar.gz) disk_listing=${lat}s paused=$paused"
  fi
  n=$((n + 1)); sleep 180
done
