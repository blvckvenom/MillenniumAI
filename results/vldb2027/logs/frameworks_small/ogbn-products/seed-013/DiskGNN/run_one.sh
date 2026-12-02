#!/bin/bash
# Una corrida (dataset, semilla) de DiskGNN de punta a punta, con el protocolo
# de la campana 2026-07-14 (mismos hiperparametros que MillenniumDB/PyG/DGL).
#
#   prepare (una vez por dataset) -> sampling -> packing -> train+captura -> eval
#
# El arbol de DiskGNN NO se toca: lr, scheduler coseno y semilla se inyectan
# desde capture.py, y el muestreo se siembra con seeded_run.py.
#
# Uso: run_one.sh <cora|ogbn-arxiv|ogbn-products> <seed> [--no-cosine]
set -uo pipefail

DS=${1:?dataset}
SEED=${2:?seed}
COSINE=${3:---cosine}

PY="${AMW_DISKGNN_PYTHON:?}"
EX="${AMW_DISKGNN_EX:?}"
H="$AMW_RUN_DIR"
STORE="$AMW_RUN_DIR/store"
LOGS="$AMW_RUN_DIR/logs"
RES="$AMW_RUN_DIR/diskgnn.csv"

# Protocolo por dataset (identico al de la campana).
#
# PACK/GPUC/CPUC no son libres: batched_packing.py:210 tiene
# `assert disk_cache_num + num_entries < dataset.num_nodes`, o sea que la cache
# de memoria NO puede contener todos los nodos. En estos tres grafos la matriz de
# features cabe de sobra en RAM, asi que cualquier cache realista dispara esa
# asercion y DiskGNN se niega a correr. Para obtener un numero hay que darle una
# cache menor que la matriz, y el criterio elegido es el unico defendible: la
# MISMA fraccion que usa en papers100M, 5 GB sobre 53 GiB = 8.79%, con el mismo
# reparto 40/60 entre GPU y CPU que run_05_sweep.sh (2e9 / 3e9).
# La accuracy no depende de este tamano: el empaquetado es una permutacion sin
# perdida (feat_packing.py:192), asi que la cache solo mueve I/O y tiempo.
case "$DS" in
  cora)          FANOUT="5,10";  BS=64;   DROP=0.5; LR=0.01;  EP=50; PACK=1.365e6; GPUC=5.46e5;  CPUC=8.19e5 ;;
  ogbn-arxiv)    FANOUT="10,15"; BS=1024; DROP=0.5; LR=0.01;  EP=50;  PACK=7.624e6; GPUC=3.05e6;  CPUC=4.574e6 ;;
  ogbn-products) FANOUT="5,10";  BS=512;  DROP=0.3; LR=0.005; EP=50;  PACK=8.614e7; GPUC=3.446e7; CPUC=5.168e7 ;;
  *) echo "dataset desconocido: $DS"; exit 2 ;;
esac

CKPT=$H/ckpts/${DS}_s${SEED}
SUBG="$STORE/${DS}-${BS}-${FANOUT}-1.0"
AUX="$SUBG/cache-size-${PACK}/blowup--1.0"
mkdir -p "$LOGS" "$LOGS/csv" "$CKPT" "$STORE"
rm -f "$CKPT"/ckpt_after_ep*.pt

export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
cd "$EX" || exit 1
mkdir -p logs acc/logs

stage () {  # stage <nombre> <cmd...>; imprime "STAGE <nombre> <segundos>"
  local name=$1; shift
  local t0=$(date +%s.%N)
  "$@" > "$LOGS/${DS}_s${SEED}_${name}.log" 2>&1
  local rc=$?
  local dt=$(echo "$(date +%s.%N) - $t0" | bc)
  printf 'STAGE %-8s %8.2fs rc=%d\n' "$name" "$dt" "$rc"
  if [ $rc -ne 0 ]; then
    echo "--- fallo en $name, ultimas lineas ---"
    tail -25 "$LOGS/${DS}_s${SEED}_${name}.log"
    return $rc
  fi
  echo "$dt" > "$LOGS/.t_${DS}_s${SEED}_${name}"
  return 0
}

echo "=== $DS seed=$SEED fanout=$FANOUT bs=$BS lr=$LR drop=$DROP ep=$EP cosine=${COSINE} ==="

# 1) prepare: independiente de la semilla, se hace una sola vez por dataset.
if [ ! -f "$STORE/${DS}-offgs/conf.json" ]; then
  stage prepare "$PY" prepare_dataset.py --dataset "$DS" --store-path "$STORE" || exit 1
else
  echo "STAGE prepare      cache  (ya existe ${DS}-offgs)"
fi

# 2) muestreo offline, sembrado.
stage sample "$PY" "$H/seeded_run.py" "$SEED" "$EX/sampling.py" \
  --dataset "$DS" --fanout "$FANOUT" --batchsize "$BS" \
  --store-path "$STORE" --ratio 1.0 --log "$LOGS/csv/sample.csv" || exit 1

# 3) empaquetado de features.
rm -rf "$AUX"
stage pack "$PY" "$H/seeded_run.py" "$SEED" "$EX/batched_packing.py" \
  --dataset "$DS" --fanout "$FANOUT" --batchsize "$BS" \
  --feat-cache-size "$PACK" --store-path "$STORE" --ratio 1.0 --blowup -1 \
  --log "$LOGS/csv/pack.csv" || exit 1

# 4) entrenamiento con el codigo del repo + captura de un checkpoint por epoca.
stage train "$PY" "$H/capture.py" --ckpt-dir "$CKPT" --dataset "$DS" --dir "$STORE" \
  --fanout "$FANOUT" --batchsize "$BS" --dropout "$DROP" --lr "$LR" \
  --num-epoch "$EP" --seed "$SEED" $COSINE \
  --gpu-cache-size "$GPUC" --cpu-cache-size "$CPUC" --log "$LOGS/csv/train.csv" || exit 1

# 5) accuracy en cada epoca; el protocolo reporta test en la de mejor validacion.
stage eval "$PY" "$H/evaluate.py" --examples "$EX" --dir "$STORE" --dataset "$DS" \
  --fanout "$FANOUT" --batchsize "$BS" --dropout "$DROP" --seed "$SEED" \
  --every 1 --hot-cache-size 2e9 --ckpt-dir "$CKPT" \
  --out "$H/curve_${DS}.csv" || exit 1

SUM=$(grep -h "RESUMEN" "$LOGS/${DS}_s${SEED}_eval.log" | tail -1)
echo "$SUM"

# Tiempo del sistema bajo prueba: muestreo + empaquetado + entrenamiento.
# prepare se excluye por ser un costo unico por dataset, igual que en la campana.
T=0
for s in sample pack train; do
  f="$LOGS/.t_${DS}_s${SEED}_${s}"
  [ -f "$f" ] && T=$(echo "$T + $(cat $f)" | bc)
done
BV=$(awk '{for(i=1;i<=NF;i++) if($i ~ /^best_val=[0-9.]+$/) {split($i,v,"="); print v[2]}}' <<<"$SUM")
TB=$(sed -n 's/.*test_at_best_val=\([0-9.]*\).*/\1/p' <<<"$SUM")
BE=$(sed -n 's/.*best_epoch=\([0-9]*\).*/\1/p' <<<"$SUM")
[ -f "$RES" ] || echo "system,dataset,seed,best_val,test_at_best_val,best_epoch,time_pipeline_s,epochs" > "$RES"
echo "diskgnn,$DS,$SEED,$BV,$TB,$BE,$T,$EP" >> "$RES"
echo "=== LISTO $DS seed=$SEED  test@bestval=$TB  pipeline=${T}s ==="
