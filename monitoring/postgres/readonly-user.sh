#!/bin/sh
set -eu

psql \
  --set=ON_ERROR_STOP=1 \
  --set=readonly_password="$POSTGRES_READONLY_PASSWORD" \
  --username "$POSTGRES_USER" \
  --dbname "$POSTGRES_DB" <<'SQL'
SELECT 'bootstrapping read-only role';
SELECT format(
    CASE
        WHEN EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'grafana_readonly')
        THEN 'ALTER ROLE grafana_readonly LOGIN PASSWORD %L'
        ELSE 'CREATE ROLE grafana_readonly LOGIN PASSWORD %L'
    END,
    :'readonly_password'
) \gexec
ALTER ROLE grafana_readonly NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION;
GRANT CONNECT ON DATABASE velov TO grafana_readonly;
GRANT USAGE ON SCHEMA public TO grafana_readonly;
GRANT SELECT ON ALL TABLES IN SCHEMA public TO grafana_readonly;
ALTER DEFAULT PRIVILEGES FOR ROLE velov IN SCHEMA public
    GRANT SELECT ON TABLES TO grafana_readonly;
SQL
