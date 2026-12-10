#!/bin/sh
# Writes the secrets deploy/compose.yaml reads, once. Never overwrites one that exists.
#
#   webhud_token   full token: the card, the desk (/desk) and the web app
#                  (secrets/shim_token, its name before 2026-12-10, is copied here if present, so
#                  a card already paired keeps its token; the old file is left where it is)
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
if [ -s secrets/shim_token ] && [ ! -s secrets/webhud_token ]; then
  cp -p secrets/shim_token secrets/webhud_token
  echo "copied  secrets/shim_token to secrets/webhud_token"
fi
for name in webhud_token metrics_token grafana_admin; do
  if [ -s "secrets/$name" ]; then
    echo "kept    secrets/$name"
  else
    python3 -c 'import secrets, sys; sys.stdout.write(secrets.token_urlsafe(32))' > "secrets/$name"
    chmod 0644 "secrets/$name"
    echo "wrote   secrets/$name"
  fi
done
# For deploy/compose.postgres.yaml: the app database's password, and the libpq password file the
# WebHUD reads it from (host:port:db:user:password). libpq ignores a password file other users can read,
# so appdb_pgpass is 0600; the WebHUD runs as the user who owns it (TRADECARD_UID). Postgres reads
# appdb_password as its own user, so that one is 0644 inside the 0700 directory, like the tokens.
if [ ! -s secrets/appdb_password ]; then
  python3 -c 'import secrets, sys; sys.stdout.write(secrets.token_urlsafe(32))' > secrets/appdb_password
  chmod 0644 secrets/appdb_password
  echo "wrote   secrets/appdb_password"
else
  echo "kept    secrets/appdb_password"
fi
if [ ! -s secrets/appdb_pgpass ]; then
  printf 'appdb:5432:webhud:webhud:%s\n' "$(cat secrets/appdb_password)" > secrets/appdb_pgpass
  chmod 0600 secrets/appdb_pgpass
  echo "wrote   secrets/appdb_pgpass"
else
  echo "kept    secrets/appdb_pgpass"
fi
echo "The HUD token is in deploy/secrets/metrics_token; the card, desk and app token in deploy/secrets/webhud_token."
