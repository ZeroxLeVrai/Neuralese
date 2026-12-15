#!/bin/sh
# Pilote autonome : corpus -> sondes -> rapport. Chaque etape reprend la ou elle
# s'est arretee ; relancer le script = reprendre le travail, jamais repeter.
# Usage :  sh latent/night.sh            # au premier plan
#          nohup sh latent/night.sh &    # pendant votre absence
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(dirname "$HERE")
cd "$ROOT"

if [ ! -d "$ROOT/.venv" ]; then
  echo "environnement absent — lancez d'abord : sh latent/setup.sh"
  exit 1
fi
. "$ROOT/.venv/bin/activate"

LOG="$ROOT/latent/runs/night_$(date +%Y%m%d_%H%M%S).log"
mkdir -p "$ROOT/latent/runs"
echo "=== nuit latente — log : $LOG ==="

fail=0
for stage in corpus probe eval; do
  echo "--- etape $stage ($(date +%H:%M:%S)) ---" | tee -a "$LOG"
  python "latent/$stage.py" 2>&1 | tee -a "$LOG" || fail=1
done

if [ "$fail" = 0 ]; then
  echo "=== TERMINE : resultats dans latent/runs/report.md ===" | tee -a "$LOG"
else
  echo "=== UN PROBLEME : voir $LOG (relancer night.sh pour reprendre) ===" | tee -a "$LOG"
fi
exit $fail
