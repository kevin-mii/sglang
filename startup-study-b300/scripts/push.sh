#!/bin/bash
# Sync /workspace/study (scripts, logs summary, report) into the report worktree and push.
set -e
D=/workspace/report-wt/startup-study-b300
mkdir -p $D
rm -rf $D; mkdir -p $D; (cd /workspace/study && tar --exclude="*.mp4" --exclude=prs --exclude=flashpack_out --exclude=__pycache__ --exclude="*.png" --exclude="*.raw" -cf - .) | tar -xf - -C $D
[ -f /workspace/study/REPORT_B300.md ] && cp /workspace/study/REPORT_B300.md $D/
cd /workspace/report-wt
git add -A startup-study-b300
git commit -q -m "${1:-startup study B300: update}

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" || true
git push -q fork startup-study-b300
