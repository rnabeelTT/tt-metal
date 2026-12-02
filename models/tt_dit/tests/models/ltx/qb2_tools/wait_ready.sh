#!/bin/bash
LOG=$1
until [ -s "$LOG" ] && grep -q -E "Application startup complete|load failed|startup failed" "$LOG"; do sleep 5; done
grep -E "ready in|load failed|startup failed" "$LOG" | cut -c1-200
grep -q "Application startup complete" "$LOG"
