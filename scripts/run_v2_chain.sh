#!/usr/bin/env bash
# v2 gece zinciri (insansız): arama → v2 eğitimleri → v2 değerlendirme → 448 önbelleği → 448 eğitimleri →
# 448 değerlendirme. Her aşamanın başı ve sonu zaman damgasıyla <logs>/chain.log dosyasına yazılır.
#
# Kullanım: scripts/run_v2_chain.sh [--smoke]
#   --smoke: aynı zincir küçük ayarlarla (1 epoch, kümeler başına 64 örnek); her şey outputs/smoke_search/ altına,
#            config'ler outputs/smoke_search/configs/ altına yazılır. 448 önbelleği (data/processed/448) gerçektir.
#
# Yeniden başlatılabilir: tamamlanan aşama <logs>/chain_state/<aşama>.done ile atlanır; aşamaların içinde de
# tamamlanmış arama adımları ve eğitimler (train_time.json) atlanır, yarım kalanlar baştan eğitilir.
set -Eeuo pipefail

SELF="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
if [[ -z "${V2_CHAIN_CAFFEINATED:-}" ]] && command -v caffeinate >/dev/null 2>&1; then
  export V2_CHAIN_CAFFEINATED=1
  exec caffeinate -i bash "$SELF" "$@"          # uyku engellenir (ekran kapanabilir)
fi
cd "$(dirname "$SELF")/.."
source .venv/bin/activate
export PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1

SMOKE=0
for arg in "$@"; do
  case "$arg" in
    --smoke) SMOKE=1 ;;
    *) echo "Bilinmeyen argüman: $arg (kullanım: $0 [--smoke])" >&2; exit 2 ;;
  esac
done

if [[ $SMOKE -eq 1 ]]; then
  ROOT=outputs/smoke_search
  SEARCH_OUT=$ROOT
  CONFIGS=$ROOT/configs
  SMALL=(--max-epochs 1 --min-epochs 1 --limit 64)
else
  ROOT=outputs
  SEARCH_OUT=outputs/search
  CONFIGS=configs
  SMALL=()
fi
LOGS=$ROOT/logs
STATE=$LOGS/chain_state
V2=$CONFIGS/v2_chosen.yaml
HI=$CONFIGS/hires448_chosen.yaml
mkdir -p "$STATE"

log() { echo "$(date '+%F %T') $*" | tee -a "$LOGS/chain.log"; }
trap 'log "HATA: zincir durdu (satır $LINENO, çıkış $?). Yeniden çalıştırınca kaldığı yerden devam eder."' ERR

stage() {   # stage AD komut... → tamamlanmışsa atlar; değilse çalıştırır ve işaretler
  local name=$1; shift
  if [[ -f "$STATE/$name.done" ]]; then log "atlandı (tamamlanmış): $name"; return 0; fi
  log "başlıyor: $name"
  "$@"
  touch "$STATE/$name.done"
  log "bitti: $name"
}

run_logged() {   # run_logged LOG komut... → çıktı hem ekrana hem LOG dosyasına
  local logfile=$1; shift
  mkdir -p "$(dirname "$logfile")"
  "$@" 2>&1 | tee "$logfile"
}

search() {
  run_logged "$LOGS/search.log" python scripts/search.py --base configs/search_base.yaml --out "$SEARCH_OUT" \
    --configs-out "$CONFIGS" --outputs-root "$ROOT" ${SMALL[@]+"${SMALL[@]}"}
}

train_all() { bash scripts/run_all.sh "$1" ${SMALL[@]+"${SMALL[@]}"}; }

evaluate() {   # evaluate CONFIG BETİK
  run_logged "$LOGS/$(basename "$1" .yaml)/$2.log" python "scripts/$2.py" --config "$1"
}

cache_complete() {   # config'teki processed_dir manifestteki her case_id için PNG içeriyor mu
  python -c '
import sys
from pathlib import Path
import pandas as pd
from src.config import load_config
cfg = load_config(sys.argv[1])
out = Path(cfg["paths"]["processed_dir"])
ids = pd.read_csv(cfg["paths"]["manifest"])["case_id"]
missing = sum(not (out / f"{c}.png").exists() for c in ids)
print(f"{out}: {len(ids) - missing}/{len(ids)} görüntü")
sys.exit(1 if missing else 0)' "$1"
}

hires_cache() {
  if cache_complete "$HI"; then log "448 önbelleği tam, atlandı"; return 0; fi
  run_logged "$LOGS/hires448_chosen/preprocess.log" python scripts/preprocess.py --config "$HI"
  cache_complete "$HI"
}

log "=== zincir başladı (smoke=$SMOKE, kök $ROOT, config'ler $CONFIGS) ==="
stage search          search
stage v2_train        train_all "$V2"
stage v2_evaluate     evaluate "$V2" evaluate_all
stage v2_analyze      evaluate "$V2" analyze_extras
stage v2_explain      evaluate "$V2" explain
stage hires_cache     hires_cache
stage hires_train     train_all "$HI"
stage hires_evaluate  evaluate "$HI" evaluate_all
stage hires_analyze   evaluate "$HI" analyze_extras
log "=== zincir bitti ==="
