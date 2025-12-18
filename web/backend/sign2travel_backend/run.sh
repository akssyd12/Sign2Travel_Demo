#!/usr/bin/env bash
set -e

cd "$(dirname "$0")"

# .env 있으면 로드
if [ -f .env ]; then
  set -a
  source .env
  set +a
fi

./gradlew bootRun
