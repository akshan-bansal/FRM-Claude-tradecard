#!/bin/sh
# Writes the secrets deploy/compose.yaml reads, once. Never overwrites one that exists.
#
#   shim_token     full token: the card and the desk (/desk)
#   metrics_token  read-only token: Prometheus and the HUD (/metrics, /v1/device, /hud)
#   grafana_admin  Grafana's admin password (user: admin)
#
# The directory is 0700 so other users on this machine cannot read it. The files are 0644 because a
# compose secret is a bind mount that keeps its mode, and Prometheus (uid 65534) and Grafana (uid 472)
# must read theirs. ib_password is not written here: for the ib profile, put your IB paper password in
# deploy/secrets/ib_password yourself (chmod 0644; the gateway container reads it).
set -eu
cd "$(dirname "$0")"
mkdir -p secrets
chmod 0700 secrets
for name in shim_token metrics_token grafana_admin; do
  if [ -s "secrets/$name" ]; then
    echo "kept    secrets/$name"
  else
    python3 -c 'import secrets, sys; sys.stdout.write(secrets.token_urlsafe(32))' > "secrets/$name"
    chmod 0644 "secrets/$name"
    echo "wrote   secrets/$name"
  fi
done
echo "The HUD token is in deploy/secrets/metrics_token; the card and desk token in deploy/secrets/shim_token."
