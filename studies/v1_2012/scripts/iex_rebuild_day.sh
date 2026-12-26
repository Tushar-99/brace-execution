#!/bin/bash
# Rebuild one verified GCS capture. Publish a completion marker only after
# the filtered records and each reconstructed symbol archive pass validation.
set -euo pipefail
root=${BRACE_DOWNLOAD_ROOT:-/wd/users/s24124/BRACE}
cd "$root"
d=${1:?supply YYYYMMDD}
[[ "$d" =~ ^[0-9]{8}$ ]] || exit 2
day="${d:0:4}-${d:4:2}-${d:6:2}"
st=data/iex/stage
out=data/iex/deepplus
lob=data/iex/lobster
py=${BRACE_PYTHON:-/wd/users/s24124/BRACE/.venv/bin/python}
exec 9>"$st/.rebuild-$d.lock"
flock 9
[[ ! -e "$lob/_done_$day" ]] || exit 0
mapfile -t syms < "$out/_symbols.txt"
work=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/brace-iex-$d.XXXXXXXX")
stage=$(mktemp -d "$lob/.rebuild-$d.XXXXXXXX")
trap 'rm -rf -- "$work" "$stage"' EXIT
if [[ ! -s "$out/$d.bin.zst" || ! -f "$out/$d.done" ]]; then
    "${CC:-cc}" -O3 -std=c11 tools/iex_filter.c -o "$work/iex_filter"
    t0=$SECONDS
    "$py" -I tools/iex_capture.py "$d" "$st" --stream-verified | pigz -dc -p 2 | "$work/iex_filter" "${syms[@]}" 2>"$work/filter.log" | zstd -3 -q -T2 -o "$work/events.zst"
    awk '/^PACKETS/ && $2>0 && $4>0 && $6>0 && $8==0 {ok=1} END{exit !ok}' "$work/filter.log"
    zstd -tq "$work/events.zst"
    cp "$work/events.zst" "$stage/events.zst"
    cp "$work/filter.log" "$stage/filter.log"
    printf '%s %s %s %ss %s\n' "$d" "$(stat -c %s "$st/$d.pcap.gz")" "$(stat -c %s "$stage/events.zst")" "$(( SECONDS - t0 ))" "$(head -1 "$work/filter.log")" > "$stage/done"
    mv "$stage/events.zst" "$out/$d.bin.zst"
    mv "$stage/filter.log" "$out/$d.log"
    mv "$stage/done" "$out/$d.done"
fi
zstd -dcq "$out/$d.bin.zst" > "$work/events.bin"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
# Scan a node-local memory map in four workers, retaining the original symbol order.
pids=()
for ((i=0; i<4; i++)); do
    group=()
    for ((j=i; j<${#syms[@]}; j+=4)); do group+=("${syms[j]}"); done
    (( ${#group[@]} )) || continue
    only=$(IFS=,; echo "${group[*]}")
    "$py" -I -u tools/itch_to_lobster.py --epoch --only "$only" "$work/events.bin" "$day" "$stage" "${syms[@]}" > "$stage/group$i.log" 2>&1 &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
if (( rc )); then cat "$stage"/group*.log >&2; exit 1; fi
"$py" - "$stage" "$day" "${syms[@]}" <<'PY'
import sys, zipfile
from pathlib import Path
import numpy as np
folder, day, *symbols = sys.argv[1:]
for stock in symbols:
    path = Path(folder) / f"{stock}_{day}_lob10.npz"
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise ValueError(f"CRC failure in {path}")
    with np.load(path, allow_pickle=False) as z:
        t = z["time"]
        if not len(t) or not np.isfinite(t).all() or (np.diff(t) < 0).any() or z["ob"].shape != (len(t), 40):
            raise ValueError(f"Invalid reconstructed book in {path}")
print(f"Validated {len(symbols)} archives for {day}", flush=True)
PY
cat "$stage"/group*.log > "$stage/rebuild.log"
mv "$stage"/*.npz "$lob/"
mv "$stage/rebuild.log" "$lob/rebuild_$day.log"
# Keep the verified original without consuming a download staging slot.
archive=data/iex/pcap
mkdir -p "$archive"
if [[ -e "$st/$d.pcap.gz" ]]; then
    [[ ! -e "$archive/$d.pcap.gz" ]] || { echo "Capture already archived for $day" >&2; exit 1; }
    cp "$st/$d.verified.json" "$archive/$d.verified.json"
    mv "$st/$d.pcap.gz" "$archive/$d.pcap.gz"
fi
touch "$lob/_done_$day"
