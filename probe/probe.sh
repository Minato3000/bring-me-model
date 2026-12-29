#!/bin/sh
# Prints this machine's specs as JSON for bring-me-model.
# Read-only: changes nothing and sends nothing. No hostname, user name or GPU UUID.
# Usage: sh probe.sh [model-directory] > specs.json
LC_ALL=C
export LC_ALL

target=${1:-.}

# A JSON string, or null when empty. Quotes, backslashes and control characters are dropped.
str() {
  s=$(printf '%s' "$1" | tr -d '"\\\000-\037')
  if [ -n "$s" ]; then printf '"%s"' "$s"; else printf 'null'; fi
}

# A JSON integer, or null when the value is not a plain number.
num() {
  case $1 in
    '' | *[!0-9]*) printf 'null' ;;
    *) printf '%s' "$1" ;;
  esac
}

gpus=''
if command -v nvidia-smi >/dev/null 2>&1 &&
  csv=$(nvidia-smi --query-gpu=index,name,memory.total,memory.free,driver_version \
    --format=csv,noheader,nounits 2>/dev/null); then
  while IFS=, read -r index name total free driver; do
    [ -n "$index" ] || continue
    gpu=$(printf '{"index":%s,"name":%s,"memoryTotalMiB":%s,"memoryFreeMiB":%s,"driverVersion":%s}' \
      "$(num "$index")" "$(str "${name# }")" "$(num "${total# }")" "$(num "${free# }")" "$(str "${driver# }")")
    gpus=${gpus:+$gpus,}$gpu
  done <<EOF
$csv
EOF
fi

mem_total=$(awk '/^MemTotal:/ {print int($2 / 1024)}' /proc/meminfo 2>/dev/null)
mem_free=$(awk '/^MemAvailable:/ {print int($2 / 1024)}' /proc/meminfo 2>/dev/null)
disk_free=$(df -Pk -- "$target" 2>/dev/null | awk 'NR == 2 {print int($4 / 1024)}')

docker_version=''
compose_version=''
toolkit=false
if command -v docker >/dev/null 2>&1; then
  docker_version=$(docker version --format '{{.Server.Version}}' 2>/dev/null)
  compose_version=$(docker compose version --short 2>/dev/null)
  case $(docker info --format '{{json .Runtimes}}' 2>/dev/null) in
    *'"nvidia"'*) toolkit=true ;;
  esac
fi
command -v nvidia-ctk >/dev/null 2>&1 && toolkit=true

printf '{"schemaVersion":1,"os":%s,"arch":%s,"cpuCores":%s,"memoryTotalMiB":%s,"memoryAvailableMiB":%s,"diskFreeMiB":%s,"gpus":[%s],"dockerVersion":%s,"composeVersion":%s,"nvidiaContainerToolkit":%s}\n' \
  "$(str "$(uname -s)")" "$(str "$(uname -m)")" "$(num "$(nproc 2>/dev/null)")" \
  "$(num "$mem_total")" "$(num "$mem_free")" "$(num "$disk_free")" "$gpus" \
  "$(str "$docker_version")" "$(str "$compose_version")" "$toolkit"
