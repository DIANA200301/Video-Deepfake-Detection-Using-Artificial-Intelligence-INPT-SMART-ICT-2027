#!/usr/bin/env bash
set -eu
mkdir -p reports
failed=0
for component in web api; do
  image="prisme-${component}:local"
  if ! docker image save "$image" -o "reports/$component.tar"; then failed=1; continue; fi
  scan() {
    docker run --rm -v "$PWD/reports:/reports" -v prisme-trivy:/root/.cache aquasec/trivy:0.61.1 image --input "/reports/$component.tar" "$@"
  }
  scan --format cyclonedx --output "/reports/$component.cdx.json" || failed=1
  scan --scanners vuln,secret --severity UNKNOWN,LOW,MEDIUM,HIGH,CRITICAL --exit-code 1 || failed=1
  rm -f "reports/$component.tar"
done
exit "$failed"
