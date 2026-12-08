#!/bin/bash
cd /workspace/study
(export PYTHONPYCACHEPREFIX=/workspace/pycache; unset PYTHONDONTWRITEBYTECODE; ./scripts/run_gen.sh pyc_prime warm)
echo "outer env pycache prefix set? ${PYTHONPYCACHEPREFIX:-no}"
./scripts/batch1.sh
