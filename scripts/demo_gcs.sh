#!/usr/bin/env bash
# Hedef hattini yer istasyonuna (github.com/l4NGEL/yer-istasyonu-qt) baglar.
# Bir Anti-UAV410 test dizisini 30 fps canli akis gibi oynatir; her islenen kare icin
#   - hedef mesaji (surum 2, 54 bayt, kutu dahil)  -> UDP HOST:5700
#   - islenen kare (RTP/H.264)                     -> UDP HOST:5600
# yollar. Kutu ve goruntu ayni kareden uretilir.
#
#   scripts/demo_gcs.sh [DIZI] [HOST] [EK_BAYRAKLAR...]
#   scripts/demo_gcs.sh 3700000000002_132726_2 127.0.0.1 --max-frames 600
set -euo pipefail
cd "$(dirname "$0")/.."
SEQ="${1:-3700000000002_132726_2}"
HOST="${2:-127.0.0.1}"
shift $(( $# > 2 ? 2 : $# ))
SPLIT="${SPLIT:-test}"
ENGINE="${ENGINE:-checkpoints/yolo26s-p2_antiuav_fp16.engine}"

# identity sync=true: kareler zaman damgasina gore (30 fps) verilir, dosyadan okunma hiziyla degil.
SRC="multifilesrc location=/data/antiuav410/${SPLIT}/${SEQ}/%06d.jpg start-index=1 caps=image/jpeg,framerate=30/1"
SRC+=" ! jpegdec ! videoconvert ! video/x-raw,format=BGR ! identity sync=true ! appsink"

scripts/docker_trt.sh "cpp/build-trt/iha_track --engine ${ENGINE} --source '${SRC}' \
  --udp ${HOST}:5700 --video-out udp://${HOST}:5600 \
  --high-thr 0.3 --new-thr 0.4 --min-hits 1 --coast 5 $*"
