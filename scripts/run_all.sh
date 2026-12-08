#!/usr/bin/env bash
# 3 model × 3 tohum = 9 eğitim. Önce ana tohum (42) için üç model, sonra 43, sonra 44.
# Tamamlanmış koşular (train_time.json var) atlanır; yarıda kalırsa tekrar çalıştırmak yeterli.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTORCH_ENABLE_MPS_FALLBACK=1
mkdir -p outputs/logs
for seed in 42 43 44; do
  for model in densenet121 efficientnet_b0 densenet121_cbam; do
    run="outputs/runs/${model}_seed${seed}"
    if [[ -f "$run/train_time.json" ]]; then echo "atlandı: $run"; continue; fi
    echo "=== $(date '+%F %T') başlıyor: $model seed=$seed ==="
    python scripts/train.py --model "$model" --seed "$seed" 2>&1 | tee "outputs/logs/${model}_seed${seed}.log"
  done
done
echo "=== $(date '+%F %T') bütün eğitimler bitti ==="
