"""The deployment's standing rules, read from the files themselves (deploy/STACK.md says why each holds).

Offline: parses deploy/compose.yaml, deploy/Dockerfile, deploy/prometheus/prometheus.yml and the CI
workflows; nothing is built or pulled.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
COMPOSE = yaml.safe_load((ROOT / "deploy/compose.yaml").read_text())
SERVICES: dict = COMPOSE["services"]
TRADING = ("webhud", "kraken-paper", "ib-paper")
DIGEST = re.compile(r"^[^@\s]+:[^@\s]+@sha256:[0-9a-f]{64}$")


def test_every_pulled_image_is_pinned_by_tag_and_digest() -> None:
    for name, svc in SERVICES.items():
        if "build" in svc:
            continue
        image = svc["image"]
        default = re.sub(r"^\$\{[A-Z_]+:-(.*)\}$", r"\1", image)          # ${IB_GATEWAY_IMAGE:-<pin>}
        assert DIGEST.match(default), f"{name}: {image}"
    dockerfile = (ROOT / "deploy/Dockerfile").read_text()
    args = dict(re.findall(r"^ARG (\w+)=(\S+)$", dockerfile, re.M))
    for line in re.findall(r"^FROM (\S+)", dockerfile, re.M):
        ref = args.get(line.strip("${}"), line)
        assert DIGEST.match(ref), f"FROM {line} -> {ref}"


def test_postgres_overlay_is_pinned_unpublished_and_keeps_the_password_out_of_the_url() -> None:
    overlay = yaml.safe_load((ROOT / "deploy/compose.postgres.yaml").read_text())
    appdb, webhud = overlay["services"]["appdb"], overlay["services"]["webhud"]
    assert DIGEST.match(re.sub(r"^\$\{[A-Z_]+:-(.*)\}$", r"\1", appdb["image"])), appdb["image"]
    assert "ports" not in appdb and "ports" not in webhud          # only the WebHUD reaches it, on the network
    assert appdb["environment"]["POSTGRES_PASSWORD_FILE"].startswith("/run/secrets/")
    url = webhud["environment"]["TRADECARD_APP_DB_URL"]
    assert re.match(r"^postgresql\+psycopg://webhud@appdb:5432/webhud$", url), url   # no ':password@'
    assert webhud["environment"]["PGPASSFILE"].startswith("/run/secrets/")
    # The overlay replaces the WebHUD's secrets list, so it must still carry the two tokens.
    assert {"webhud_token", "metrics_token", "appdb_pgpass"} <= set(webhud["secrets"])


def test_published_ports_are_loopback_only() -> None:
    for name, svc in SERVICES.items():
        for port in svc.get("ports", []):
            assert str(port).startswith("127.0.0.1:"), f"{name}: {port}"
    assert "ports" not in SERVICES["ib-gateway"] and "ports" not in SERVICES["node-exporter"]


def test_paper_only_by_construction() -> None:
    assert "EXECUTION_MODE" not in yaml.safe_dump(COMPOSE)                  # the parsed file, not its comments
    assert "autonomous" not in " ".join(str(s.get("entrypoint", "")) + str(s.get("command", ""))
                                       for s in SERVICES.values())
    ib = SERVICES["ib-gateway"]["environment"]
    assert ib["TRADING_MODE"] == "paper" and ib["READ_ONLY_API"] == "yes"
    assert "${" not in ib["TRADING_MODE"]                                  # not overridable from the shell
    for runner in ("kraken-paper", "ib-paper"):
        assert "paper_" in SERVICES[runner]["entrypoint"][1]
    assert SERVICES["ib-paper"]["environment"]["IB_USE_PAPER"] == "true"   # never the live port


def test_one_state_directory_for_every_trading_process() -> None:
    mounts = set()
    for name in TRADING:
        state = [v for v in SERVICES[name]["volumes"] if v.endswith(":/data")]
        assert len(state) == 1, name
        mounts.add(state[0])
    assert mounts == {"${TRADECARD_STATE:-../state}:/data"}
    for runner in ("kraken-paper", "ib-paper"):
        assert SERVICES[runner]["environment"]["STATE_DIR"] == "/data"
    dockerfile = (ROOT / "deploy/Dockerfile").read_text()
    assert "TRADECARD_DB=/data/approval.db" in dockerfile                  # what --card-attach expects
    assert "TRADECARD_STATE_DIR=/data" in dockerfile
    # Settings (read by the atlas routes) on the same directory, from a working directory it can write
    assert "STATE_DIR=/data \\" in dockerfile and "\nWORKDIR /work\n" in dockerfile
    assert SERVICES["webhud"]["environment"]["TRADECARD_DESK_PAGE"] == "/app/pwa/desk.html"
    assert "../pwa:/app/pwa:ro" in SERVICES["webhud"]["volumes"]
    # the atlas catalogue ships in the image and the package finds it there, not in site-packages
    assert "meter_catalog.csv /app/OS-InvestmentIntelligenceDashboard/meter_catalog.csv" in dockerfile
    assert "TRADECARD_ASSET_ROOT=/app" in dockerfile


def test_prometheus_holds_only_the_read_token() -> None:
    assert SERVICES["prometheus"]["secrets"] == ["metrics_token"]
    assert SERVICES["grafana"]["secrets"] == ["grafana_admin"]
    prom = yaml.safe_load((ROOT / "deploy/prometheus/prometheus.yml").read_text())
    webhud = next(j for j in prom["scrape_configs"] if j["job_name"] == "webhud")
    assert webhud["authorization"]["credentials_file"] == "/run/secrets/metrics_token"
    webhud_env = SERVICES["webhud"]["environment"]
    assert webhud_env["TRADECARD_AUTH_TOKEN_FILE"].endswith("/webhud_token")
    assert webhud_env["TRADECARD_METRICS_TOKEN_FILE"].endswith("/metrics_token")
    # The entrypoint takes no flags, so a token never lands in argv.
    assert '\nENTRYPOINT ["webhud"]' in (ROOT / "deploy/Dockerfile").read_text()


def test_grafana_does_not_phone_home() -> None:
    env = SERVICES["grafana"]["environment"]
    for key in ("GF_ANALYTICS_REPORTING_ENABLED", "GF_ANALYTICS_CHECK_FOR_UPDATES",
                "GF_ANALYTICS_CHECK_FOR_PLUGIN_UPDATES", "GF_NEWS_NEWS_FEED_ENABLED", "GF_AUTH_ANONYMOUS_ENABLED"):
        assert env[key] == "false", key


def test_ci_installs_from_the_lock_on_pinned_runners() -> None:
    for name in ("test.yml", "release.yml", "pages.yml"):
        wf = yaml.safe_load((ROOT / ".github/workflows" / name).read_text())
        for job in wf["jobs"].values():
            assert job["runs-on"] == "ubuntu-24.04", name
    test = (ROOT / ".github/workflows/test.yml").read_text()
    assert "uv sync --frozen" in test and "pip install '." not in test
    assert "--require-hashes" in test and 'python-version: "3.13.18"' in test
    release = (ROOT / ".github/workflows/release.yml").read_text()
    assert "--build-constraints deploy/pins/build.txt --require-hashes" in release


def test_pin_files_hash_every_requirement() -> None:
    for name in ("uv.txt", "build.txt"):
        body = (ROOT / "deploy/pins" / name).read_text()
        reqs = re.findall(r"^([A-Za-z0-9_.-]+)==([^\s\\]+)", body, re.M)
        assert reqs, name
        blocks = re.split(r"^(?=[A-Za-z0-9_.-]+==)", body, flags=re.M)[1:]
        assert all("--hash=sha256:" in b for b in blocks), name
