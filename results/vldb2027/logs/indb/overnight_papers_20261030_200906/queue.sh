#!/usr/bin/env bash

set -u

cd ~/neo4j-mpgnn-thesis

QUEUE_ROOT=$(cat benchmark_runs/OVERNIGHT_PAPERS_ACTIVE)
QUEUE_LOG="$QUEUE_ROOT/queue.log"

NEO4J_HOME="$HOME/neo4j-university/neo4j"
PAPERS_CONF="$HOME/neo4j-university/neo4j/conf"
NEO4J_CONF_FILE="$PAPERS_CONF/neo4j.conf"

log() {
    echo "[$(date --iso-8601=seconds)] $*" | tee -a "$QUEUE_LOG"
}


# ============================================================
# FUNCION: RECURSOS
# ============================================================

resources() {
    {
        echo "===== $(date --iso-8601=seconds) ====="
        free -h
        df -h .
        nvidia-smi \
          --query-gpu=memory.total,memory.used,memory.free,utilization.gpu \
          --format=csv,noheader,nounits
    } >> "$QUEUE_ROOT/resources.log"
}


# ============================================================
# FUNCION: RUN SEGURO + MONITOREO
# ============================================================

run_stage() {

    NAME="$1"
    LIMIT="$2"
    DATASET="$3"
    IMPLEMENTATION="$4"

    STAGE="$QUEUE_ROOT/$NAME"
    mkdir -p "$STAGE"

    RUN_LOG="$STAGE/run.log"
    GPU_LOG="$STAGE/gpu.csv"
    MEM_LOG="$STAGE/memory.csv"
    DISK_LOG="$STAGE/disk.csv"

    log "============================================================"
    log "START STAGE: $NAME"
    log "dataset=$DATASET"
    log "implementation=$IMPLEMENTATION"
    log "timeout=$LIMIT"
    log "============================================================"

    echo "START=$(date --iso-8601=seconds)" > "$STAGE/timing.txt"


    # --------------------------------------------------------
    # GPU monitor
    # --------------------------------------------------------

    nvidia-smi \
      --query-gpu=timestamp,utilization.gpu,memory.used,memory.total \
      --format=csv,noheader,nounits \
      -l 1 \
      > "$GPU_LOG" 2>&1 &

    GPU_MON=$!


    # --------------------------------------------------------
    # RAM monitor
    # --------------------------------------------------------

    (
      while true; do
        printf "%s," "$(date '+%Y-%m-%d %H:%M:%S')"

        awk '
          /MemAvailable:/ {printf "%s,", $2}
          /SwapFree:/     {printf "%s\n", $2}
        ' /proc/meminfo

        sleep 5
      done
    ) > "$MEM_LOG" &

    MEM_MON=$!


    # --------------------------------------------------------
    # Disk monitor
    # --------------------------------------------------------

    (
      while true; do
        printf "%s," "$(date '+%Y-%m-%d %H:%M:%S')"

        df --output=avail -k . |
          tail -n 1 |
          tr -d ' '

        sleep 30
      done
    ) > "$DISK_LOG" &

    DISK_MON=$!


    # --------------------------------------------------------
    # Ejecutar benchmark en SU PROPIO process group
    # --------------------------------------------------------

    setsid timeout \
      --signal=TERM \
      --kill-after=30s \
      "$LIMIT" \
      env \
        URI=bolt://127.0.0.1:17687 \
        PYTHONPATH=src \
        PYTHONUNBUFFERED=1 \
        .venv/bin/python -m training.Main \
          --dataset "$DATASET" \
          --implementation "$IMPLEMENTATION" \
      > "$RUN_LOG" 2>&1 &

    BENCH_PID=$!

    echo "$BENCH_PID" > "$STAGE/benchmark_pid.txt"

    SAFETY_STOP=0


    # --------------------------------------------------------
    # Guard de seguridad
    # --------------------------------------------------------

    while kill -0 "$BENCH_PID" 2>/dev/null; do

        MEM_KB=$(
          awk '/MemAvailable:/ {print $2}' /proc/meminfo
        )

        DISK_KB=$(
          df --output=avail -k . |
          tail -n 1 |
          tr -d ' '
        )


        # No dejar que el host quede sin RAM.
        if [ "$MEM_KB" -lt $((4 * 1024 * 1024)) ]; then

            echo \
              "SAFETY STOP: MemAvailable <4 GiB" \
              >> "$RUN_LOG"

            SAFETY_STOP=1

            # Solo mata ESTE benchmark/process group.
            kill -TERM -- "-$BENCH_PID" 2>/dev/null || true

            sleep 10

            kill -KILL -- "-$BENCH_PID" 2>/dev/null || true

            break
        fi


        # No dejar que el filesystem baje de 15 GiB.
        if [ "$DISK_KB" -lt $((15 * 1024 * 1024)) ]; then

            echo \
              "SAFETY STOP: disk <15 GiB" \
              >> "$RUN_LOG"

            SAFETY_STOP=1

            kill -TERM -- "-$BENCH_PID" 2>/dev/null || true

            sleep 10

            kill -KILL -- "-$BENCH_PID" 2>/dev/null || true

            break
        fi

        sleep 30
    done


    wait "$BENCH_PID"
    STATUS=$?


    # --------------------------------------------------------
    # Apagar solo nuestros monitores
    # --------------------------------------------------------

    kill "$GPU_MON" "$MEM_MON" "$DISK_MON" \
      2>/dev/null || true

    wait "$GPU_MON" 2>/dev/null || true
    wait "$MEM_MON" 2>/dev/null || true
    wait "$DISK_MON" 2>/dev/null || true


    echo "$STATUS" > "$STAGE/exit_status.txt"

    echo "END=$(date --iso-8601=seconds)" \
      >> "$STAGE/timing.txt"


    # El run_* más reciente corresponde a este stage,
    # ya que no ejecutamos benchmarks paralelos.
    RESULT=$(
      ls -td experiment_results/results/run_* \
      2>/dev/null |
      head -n 1
    )

    echo "$RESULT" > "$STAGE/result_dir.txt"


    # --------------------------------------------------------
    # Resumen automático
    # --------------------------------------------------------

    {
        echo "===== $NAME ====="
        echo "Exit status: $STATUS"
        echo "Dataset: $DATASET"
        echo "Implementation: $IMPLEMENTATION"
        echo "Result: $RESULT"

        echo
        echo "===== LOG RELEVANTE ====="

        grep -E \
          'GPUFeatureCache|Training device|Val accuracy|Test accuracy|Training snapshot saved|Training duration|Stopping|SAFETY STOP|Traceback|RuntimeError|CUDA out of memory|Killed' \
          "$RUN_LOG" \
          || true

        echo
        echo "===== EXACT METRICS ====="

        if [ -f "$RESULT/measurements.csv" ]; then
            grep -E \
              '^(validation_accuracy|validation_loss|test_accuracy),' \
              "$RESULT/measurements.csv" \
              || true
        fi

        echo
        echo "===== GPU ====="

        awk -F',' '
        {
            util=$2+0
            mem=$3+0
            total=$4+0

            if (util > maxutil) maxutil=util
            if (mem > maxmem) maxmem=mem

            sum+=util
            n++

            if (total > 0)
                totalt=total
        }
        END {
            if (n) {
                printf "GPU utilization avg: %.2f %%\n",sum/n
                printf "GPU utilization max: %.0f %%\n",maxutil
                printf "VRAM max: %.0f MiB\n",maxmem
                printf "VRAM free at peak: %.0f MiB\n",totalt-maxmem
            }
        }' "$GPU_LOG"

        echo
        echo "===== RAM ====="

        awk -F',' '
        NR==1 {
            minmem=$2
            minswap=$3
        }
        {
            if ($2 < minmem) minmem=$2
            if ($3 < minswap) minswap=$3
        }
        END {
            if (NR) {
                printf "MemAvailable min: %.2f GiB\n",minmem/1024/1024
                printf "SwapFree min: %.2f GiB\n",minswap/1024/1024
            }
        }' "$MEM_LOG"

        echo
        echo "===== DISK ====="

        awk -F',' '
        NR==1 {min=$2}
        {
            if ($2 < min) min=$2
        }
        END {
            if (NR)
                printf "Disk free min: %.2f GiB\n",min/1024/1024
        }' "$DISK_LOG"

    } > "$STAGE/summary.txt"


    cat "$STAGE/summary.txt" >> "$QUEUE_LOG"

    log "END STAGE: $NAME (status=$STATUS)"

    return "$STATUS"
}



# ============================================================
# 0. PRECHECK
# ============================================================

log "===== OVERNIGHT PAPERS100M QUEUE ====="

resources


if pgrep -u "$USER" -af \
  '\.venv/bin/python -m training\.Main' \
  >/dev/null; then

    log "ERROR: ya existe training.Main activo."

    pgrep -u "$USER" -af \
      '\.venv/bin/python -m training\.Main' \
      >> "$QUEUE_LOG"

    exit 1
fi


DISK_KB=$(
  df --output=avail -k . |
  tail -n 1 |
  tr -d ' '
)

if [ "$DISK_KB" -lt $((15 * 1024 * 1024)) ]; then
    log "ERROR: menos de 15 GiB libres."
    exit 1
fi



# ============================================================
# 1. NEO4J MEMORY RECOMMENDATION
# ============================================================

log "Deteniendo SOLO Neo4j papers100M..."

NEO4J_CONF="$PAPERS_CONF" \
  "$NEO4J_HOME/bin/neo4j" stop \
  >> "$QUEUE_LOG" 2>&1 || true


log "Ejecutando memory-recommendation para 20 GiB..."

NEO4J_CONF="$PAPERS_CONF" \
  "$NEO4J_HOME/bin/neo4j-admin" \
    server memory-recommendation \
    --memory=20g \
  > "$QUEUE_ROOT/memory_recommendation.txt" \
  2>&1 || true


# Backup del config actual.
cp \
  "$NEO4J_CONF_FILE" \
  "$QUEUE_ROOT/neo4j.conf.before_overnight"


# Aplicar recomendación.
python3 - "$NEO4J_CONF_FILE" "$QUEUE_ROOT/memory_recommendation.txt" <<'PY'
import re
import sys
from pathlib import Path

conf_path = Path(sys.argv[1])
rec_path = Path(sys.argv[2])

text = conf_path.read_text()
rec = rec_path.read_text()

fallback = {
    "server.memory.heap.initial_size": "6700m",
    "server.memory.heap.max_size": "6700m",
    "server.memory.pagecache.size": "8700m",
}

values = {}

for key, default in fallback.items():

    m = re.search(
        rf"^{re.escape(key)}=(\S+)",
        rec,
        re.MULTILINE,
    )

    values[key] = m.group(1) if m else default


for key, value in values.items():

    pattern = re.compile(
        rf"^{re.escape(key)}=.*$",
        re.MULTILINE,
    )

    replacement = f"{key}={value}"

    if pattern.search(text):
        text = pattern.sub(
            replacement,
            text,
        )
    else:
        text += "\n" + replacement + "\n"


conf_path.write_text(text)

print("Applied:")
for k,v in values.items():
    print(f"{k}={v}")
PY


log "Memory config aplicado:"

grep -E \
  '^server\.memory\.(heap|pagecache)' \
  "$NEO4J_CONF_FILE" \
  >> "$QUEUE_LOG"


log "Levantando Neo4j papers100M..."

NEO4J_CONF="$PAPERS_CONF" \
  "$NEO4J_HOME/bin/neo4j" start \
  >> "$QUEUE_LOG" 2>&1


# Esperar Bolt.
READY=0

for i in $(seq 1 60); do

    if ss -ltn \
      | grep -q ':17687'; then

        READY=1
        break
    fi

    sleep 2
done


if [ "$READY" -ne 1 ]; then
    log "ERROR: Neo4j no abrió 17687."
    exit 1
fi


log "Neo4j papers100M listo en 17687."

resources



# ============================================================
# 2. CREAR GPU CACHE SMOKE
# ============================================================

python3 - <<'PY'
import json
from pathlib import Path

src = Path(
    "src/configs/training/datasets/"
    "papers100M_matched_2h.json"
)

cfg = json.loads(src.read_text())

cfg.update({
    "name": "papers100M_gpu_cache_smoke",
    "max_epochs": 1,
    "max_train_seconds": 5400,
    "max_training_size": 1024,
    "max_validation_size": 256,
    "max_test_size": 256,
    "snapshot_path":
        "benchmark_runs/papers100M_gpu_cache_smoke.pt",
    "run_test_after_training": False,
})

out = Path(
    "src/configs/training/datasets/"
    "papers100M_gpu_cache_smoke.json"
)

out.write_text(
    json.dumps(cfg, indent=2) + "\n"
)
PY


rm -f benchmark_runs/papers100M_gpu_cache_smoke.pt


# Máximo 90 minutos:
# si solo inicializar la cache tarda más que eso,
# se considera que no escala razonablemente para papers100M.
if run_stage \
    "01_gpu_cache_smoke" \
    "90m" \
    "papers100M_gpu_cache_smoke" \
    "matched_products_final"
then

    GPU_SMOKE_OK=1

else

    GPU_SMOKE_OK=0
fi



# ============================================================
# 3. SI GPU CACHE FUNCIONA:
#    CALCULAR N BATCHES PARA ~8400 s
# ============================================================

if [ "$GPU_SMOKE_OK" -eq 1 ] \
   && [ -f benchmark_runs/papers100M_gpu_cache_smoke.pt ]; then

    log "GPU cache smoke OK."

    SMOKE_RESULT=$(
      cat "$QUEUE_ROOT/01_gpu_cache_smoke/result_dir.txt"
    )

    python3 \
      "$SMOKE_RESULT/measurements.csv" \
      > "$QUEUE_ROOT/gpu_cache_batch_estimate.txt" <<'PY'
import csv
import sys

path = sys.argv[1]

rows = []

with open(path) as f:
    r = csv.reader(f)
    next(r, None)

    for row in r:
        if len(row) < 2:
            continue

        try:
            rows.append(
                (row[0], float(row[1]))
            )
        except ValueError:
            pass


def first(name):
    for e,t in rows:
        if e == name:
            return t


start = first("epoch_start")
end = first("epoch_end")

if start is None or end is None:
    raise SystemExit("No epoch timing found")

batch_seconds = end - start

# Presupuesto comparable al run NoCache observado:
# ~8420 s.
#
# Factor 0.85 porque el primer batch de papers100M
# fue más barato que el promedio de batches posteriores.
target_seconds = 8400
safety_factor = 0.85

batches = int(
    target_seconds /
    batch_seconds *
    safety_factor
)

# papers100M train:
# 1,207,179 nodos -> 1178 full batches de 1024.
batches = max(
    1,
    min(1178, batches),
)

print(batch_seconds)
print(batches)
print(batches * 1024)
PY


    BATCH_SECONDS=$(
      sed -n '1p' \
      "$QUEUE_ROOT/gpu_cache_batch_estimate.txt"
    )

    GPU_BATCHES=$(
      sed -n '2p' \
      "$QUEUE_ROOT/gpu_cache_batch_estimate.txt"
    )

    GPU_SEEDS=$(
      sed -n '3p' \
      "$QUEUE_ROOT/gpu_cache_batch_estimate.txt"
    )


    log \
      "GPU smoke batch=${BATCH_SECONDS}s; target=${GPU_BATCHES} batches (${GPU_SEEDS} seeds)."


    # --------------------------------------------------------
    # Crear config GPU cache final
    # --------------------------------------------------------

    python3 - "$GPU_SEEDS" <<'PY'
import json
import sys
from pathlib import Path

seeds = int(sys.argv[1])

src = Path(
    "src/configs/training/datasets/"
    "papers100M_matched_2h.json"
)

cfg = json.loads(src.read_text())

cfg.update({
    "name": "papers100M_gpu_cache_fixedtime",
    "max_epochs": 1,
    "max_train_seconds": 8400,
    "max_training_size": seeds,
    "max_validation_size": 256,
    "max_test_size": 256,
    "snapshot_path":
        "benchmark_runs/papers100M_gpu_cache_fixedtime_best.pt",
    "run_test_after_training": False,
})

out = Path(
    "src/configs/training/datasets/"
    "papers100M_gpu_cache_fixedtime.json"
)

out.write_text(
    json.dumps(cfg, indent=2) + "\n"
)
PY


    rm -f \
      benchmark_runs/papers100M_gpu_cache_fixedtime_best.pt


    # --------------------------------------------------------
    # GPU CACHE TRAINING FINAL
    # --------------------------------------------------------

    if run_stage \
        "02_gpu_cache_training" \
        "5h" \
        "papers100M_gpu_cache_fixedtime" \
        "matched_products_final"
    then

        GPU_TRAIN_OK=1

    else

        GPU_TRAIN_OK=0
    fi


    # --------------------------------------------------------
    # Test completo del snapshot GPU cache.
    #
    # Usamos NoCache SOLO PARA EVALUAR:
    # no modifica el modelo ni las features;
    # evita repetir el costoso prefill.
    # --------------------------------------------------------

    if [ "$GPU_TRAIN_OK" -eq 1 ] \
       && [ -f \
          benchmark_runs/papers100M_gpu_cache_fixedtime_best.pt ]; then

        python3 - <<'PY'
import json
from pathlib import Path

src = Path(
    "src/configs/training/datasets/"
    "papers100M_gpu_cache_fixedtime.json"
)

cfg = json.loads(src.read_text())

cfg.update({
    "name": "papers100M_gpu_cache_test_full",
    "max_epochs": 1,
    "load_snapshot_path":
        "benchmark_runs/papers100M_gpu_cache_fixedtime_best.pt",
    "snapshot_path": None,
    "run_test_after_training": True,
    "max_training_size": 1024,
    "max_validation_size": 256,
    "max_test_size": None,
    "eval_batch_size": 256,
})

out = Path(
    "src/configs/training/datasets/"
    "papers100M_gpu_cache_test_full.json"
)

out.write_text(
    json.dumps(cfg, indent=2) + "\n"
)
PY


        run_stage \
          "03_gpu_cache_test_full" \
          "2h" \
          "papers100M_gpu_cache_test_full" \
          "tuned_java_gpu" \
          || true

    else
        log \
          "GPU cache training no produjo snapshot: se omite su test."
    fi

else

    log \
      "GPU cache no completó smoke dentro del límite. Se registra como limitación de escalabilidad."
fi



# ============================================================
# 4. CONTROL NOCACHE CON MEMORY SPLIT TUNED
# ============================================================

log \
  "Iniciando control NoCache con el nuevo memory split."


python3 - <<'PY'
import json
from pathlib import Path

src = Path(
    "src/configs/training/datasets/"
    "papers100M_matched_2h.json"
)

cfg = json.loads(src.read_text())

cfg.update({
    "name": "papers100M_nocache_memtuned",
    "max_epochs": 1,
    "max_train_seconds": 8400,

    # Mismo volumen del experimento previo:
    # 123 batches.
    "max_training_size": 125952,

    "max_validation_size": 256,
    "max_test_size": 256,

    "snapshot_path":
        "benchmark_runs/papers100M_nocache_memtuned_best.pt",

    "run_test_after_training": False,
})

out = Path(
    "src/configs/training/datasets/"
    "papers100M_nocache_memtuned.json"
)

out.write_text(
    json.dumps(cfg, indent=2) + "\n"
)
PY


rm -f \
  benchmark_runs/papers100M_nocache_memtuned_best.pt


if run_stage \
    "04_nocache_memtuned_training" \
    "5h" \
    "papers100M_nocache_memtuned" \
    "tuned_java_gpu"
then

    NOCACHE_OK=1

else

    NOCACHE_OK=0
fi



# ============================================================
# 5. TEST COMPLETO CONTROL NOCACHE
# ============================================================

if [ "$NOCACHE_OK" -eq 1 ] \
   && [ -f \
      benchmark_runs/papers100M_nocache_memtuned_best.pt ]; then

    python3 - <<'PY'
import json
from pathlib import Path

src = Path(
    "src/configs/training/datasets/"
    "papers100M_nocache_memtuned.json"
)

cfg = json.loads(src.read_text())

cfg.update({
    "name": "papers100M_nocache_memtuned_test_full",

    "max_epochs": 1,

    "load_snapshot_path":
        "benchmark_runs/papers100M_nocache_memtuned_best.pt",

    "snapshot_path": None,

    "run_test_after_training": True,

    "max_training_size": 1024,
    "max_validation_size": 256,
    "max_test_size": None,

    "eval_batch_size": 256,
})

out = Path(
    "src/configs/training/datasets/"
    "papers100M_nocache_memtuned_test_full.json"
)

out.write_text(
    json.dumps(cfg, indent=2) + "\n"
)
PY


    run_stage \
      "05_nocache_memtuned_test_full" \
      "2h" \
      "papers100M_nocache_memtuned_test_full" \
      "tuned_java_gpu" \
      || true

else

    log \
      "NoCache training no produjo snapshot: se omite test."
fi



# ============================================================
# 6. RESUMEN FINAL
# ============================================================

log "Generando resumen final..."


{
    echo "============================================================"
    echo "OVERNIGHT PAPERS100M FINAL SUMMARY"
    echo "============================================================"
    echo
    echo "Queue root:"
    echo "$QUEUE_ROOT"

    echo
    echo "============================================================"
    echo "MEMORY RECOMMENDATION"
    echo "============================================================"

    cat "$QUEUE_ROOT/memory_recommendation.txt" \
      2>/dev/null \
      || true


    for STAGE in \
      01_gpu_cache_smoke \
      02_gpu_cache_training \
      03_gpu_cache_test_full \
      04_nocache_memtuned_training \
      05_nocache_memtuned_test_full
    do

        echo
        echo "============================================================"
        echo "$STAGE"
        echo "============================================================"

        if [ -f "$QUEUE_ROOT/$STAGE/summary.txt" ]; then
            cat "$QUEUE_ROOT/$STAGE/summary.txt"
        else
            echo "NOT RUN / NO SUMMARY"
        fi
    done


    echo
    echo "============================================================"
    echo "CURRENT RESOURCES"
    echo "============================================================"

    free -h
    df -h .

} > "$QUEUE_ROOT/FINAL_SUMMARY.txt"


log "============================================================"
log "QUEUE COMPLETADA"
log "Resumen: $QUEUE_ROOT/FINAL_SUMMARY.txt"
log "============================================================"

resources

