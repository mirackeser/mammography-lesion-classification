#!/usr/bin/env bash
# Bir config'in bütün eğitimleri: tohum sırasıyla (önce ana tohum) config'teki modeller × tohumlar.
#
# Kullanım: scripts/run_all.sh [CONFIG] [train.py ek argümanları...]
#   CONFIG varsayılan config.yaml. models, train.seeds, paths.runs_dir ve paths.logs_dir (yoksa outputs/logs)
#   config'ten okunur; loglar <logs_dir>/<config adı>/<model>_seed<k>.log dosyalarına yazılır.
#   Ek argümanlar train.py'ye aynen geçer (duman testi: --max-epochs 1 --min-epochs 1 --limit 64).
# Tamamlanmış koşular (train_time.json var) atlanır; yarıda kalan koşu baştan eğitilir. Tekrar çalıştırmak yeterli.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTORCH_ENABLE_MPS_FALLBACK=1

CONFIG="${1:-config.yaml}"
[[ $# -gt 0 ]] && shift

cfg_get() {   # cfg_get NOKTALI.ANAHTAR [VARSAYILAN] → değer (liste ise boşlukla ayrılmış)
  python -c '
import sys, yaml
value = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))
for key in sys.argv[2].split("."):
    value = value.get(key) if isinstance(value, dict) else None
if value is None:
    if len(sys.argv) < 4:
        sys.exit(f"HATA: {sys.argv[1]} içinde {sys.argv[2]} yok")
    value = sys.argv[3]
print(" ".join(map(str, value)) if isinstance(value, list) else value)' "$CONFIG" "$@"
}

RUNS_DIR="$(cfg_get paths.runs_dir)"
LOG_DIR="$(cfg_get paths.logs_dir outputs/logs)/$(basename "$CONFIG" .yaml)"
SEEDS="$(cfg_get train.seeds)"
MODELS="$(cfg_get models)"
mkdir -p "$LOG_DIR"
echo "=== $(date '+%F %T') config: $CONFIG | runs: $RUNS_DIR | loglar: $LOG_DIR ==="

for seed in $SEEDS; do
  for model in $MODELS; do
    run="$RUNS_DIR/${model}_seed${seed}"
    if [[ -f "$run/train_time.json" ]]; then echo "atlandı: $run"; continue; fi
    [[ -d "$run" ]] && echo "yarım kalmış, baştan eğitiliyor: $run"
    echo "=== $(date '+%F %T') başlıyor: $model seed=$seed ==="
    python scripts/train.py --model "$model" --seed "$seed" --config "$CONFIG" "$@" 2>&1 \
      | tee "$LOG_DIR/${model}_seed${seed}.log"
  done
done
echo "=== $(date '+%F %T') bütün eğitimler bitti: $CONFIG ==="
