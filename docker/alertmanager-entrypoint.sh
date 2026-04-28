#!/bin/sh
# Render alertmanager.yml from a template using environment variables, then
# exec the real alertmanager binary. Keeps secrets in .env, never in YAML.
set -eu

TEMPLATE="${ALERTMANAGER_CONFIG_TEMPLATE:-/etc/alertmanager/alertmanager.yml.template}"
TARGET="${ALERTMANAGER_CONFIG_FILE:-/etc/alertmanager/alertmanager.yml}"

if [ -f "$TEMPLATE" ]; then
  envsubst < "$TEMPLATE" > "$TARGET"
fi

exec /bin/alertmanager "$@"
