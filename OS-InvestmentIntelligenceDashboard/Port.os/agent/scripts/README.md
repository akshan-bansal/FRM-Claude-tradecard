# Port.os device scripts

The external commands behind the agent's state-changing routes, as named in
[commands.example.json](../commands.example.json). They are Python 3 standard library only, written for
Linux on the GenMachine, and installed to `/opt/portos/bin/`.

| Script | Agent route | What it does |
|---|---|---|
| `install-app APP VERSION` | `POST /v1/apps/install`, `/update`, `/rollback` | Fetches, verifies and switches in an app package |
| `remove-app APP` | `DELETE /v1/apps/<app>` | Stops the app's service and deletes it |
| `apply-ota VERSION` | `POST /v1/system/ota` | Builds the new agent release beside the live one, then switches |
| `plc-command COMMAND` | `POST /v1/process/command` | Hands start/stop/pause/resume/reset/estop to a PLC driver |
| `say --voice VOICE` | `POST /v1/voice/test` | Speaks stdin through Piper and aplay |

## Safe by default

- **Nothing is configured, so nothing happens.** With no `/etc/portos/scripts.json`, `install-app` and
  `apply-ota` refuse (no repository), `plc-command` refuses (driver `none`), and `say` refuses until a voice
  is installed. A refusal exits 2, the agent answers 502, and the agent's state does not change.
- **Every download is checked.** A package needs a `.sha256`, and a `.sig` signed by the key in
  `trusted_key` unless you set `require_signature: false`. Only `https://` and `file://` are accepted
  (`allow_http` exists for closed networks). Downloads are capped at `max_download_mb`.
- **Archives are checked before unpacking.** Absolute paths, `..`, links leaving the package and device
  files are refused. The manifest inside must name the same app and version that were requested.
- **Nothing goes live half-done.** Apps and releases are unpacked and checked in their own folder, then
  switched in with one symlink rename. A failure leaves the running version alone.
- **Rollback works offline.** The previous app version and the previous agent release stay on disk.
- **Input is validated twice.** App ids, versions, core apps and process commands use the same rules as
  the agent (`tests/test_scripts.py` checks they match), and voice names cannot be paths.
- **`--dry-run`** (or `PORTOS_DRY_RUN=1`) on every script prints the plan and changes nothing.

Each script prints one JSON object on stdout. Exit codes are 0 done, 1 failed while acting, 2 refused.

## Configuration: `/etc/portos/scripts.json`

Start from [scripts.example.json](scripts.example.json). Keys you leave out take the defaults in
`_portos_common.py`. Set `PORTOS_SCRIPTS_CONFIG` to use another file.

| Key | Default | Used by |
|---|---|---|
| `repo_url` | none | install-app: `<repo_url>/<app>/<version>/<app>-<version>.tar.gz` |
| `ota_url` | none | apply-ota: `<ota_url>/portos-<version>.tar.gz` |
| `trusted_key` | `/etc/portos/release-signing.pub.pem` | both: RSA or EC public key for `.sig` files |
| `require_signature` | `true` | both |
| `apps_dir`, `releases_dir` | `/opt/portos/apps`, `/opt/portos/releases` | install-app, remove-app, apply-ota |
| `restart_agent` | none | apply-ota: argv to run after switching, otherwise it reports `restart_required` |
| `service_cmd` | `["systemctl"]` | install-app, remove-app: `restart` / `stop` of `genmachine-app-*` units |
| `plc` | `{"driver": "none"}` | plc-command: `none`, `file` (with `path`), or `module:Class` (with `driver_path`) |
| `tts` | piper, `aplay -q`, `/opt/portos/voices` | say |

## Package formats

Build both with [tools/make_bundle.py](../tools/make_bundle.py) on a build machine. It also writes the
`.sha256` and, with `--key`, the `.sig`.

**App package** `<app>-<version>.tar.gz`: any files, plus `portos-app.json`:
`{"app": "ocr_scanner", "version": "1.2.0", "service": "genmachine-app-ocr"}`. `service` is optional and must
be a `genmachine-app-*` unit. It is restarted after install and stopped before removal.

**Agent release** `portos-<version>.tar.gz`: `release.json` (`{"version": ...}`), `wheels/` (the
`portos_agent` wheel and any dependencies), and `bin/` (these scripts). `apply-ota` builds a fresh venv
inside the release folder and installs from `wheels/` with `--no-index`, so the device needs no internet.

## Device layout and install

```
/opt/portos/releases/<version>/{venv,bin,wheels,release.json}
/opt/portos/releases/current -> <version>
/opt/portos/venv -> releases/current/venv        (fixed; made once)
/opt/portos/bin  -> releases/current/bin         (fixed; made once)
/opt/portos/apps/<app>/<version>/,  /opt/portos/apps/<app>/current -> <version>
/opt/portos/voices/<voice>.onnx and .onnx.json
```

First install, as root, from a release bundle built with `make_bundle.py release` (needs `python3-venv`):

```bash
mkdir -p /opt/portos/releases/0.1.0 /opt/portos/apps && tar -xzf portos-0.1.0.tar.gz -C /opt/portos/releases/0.1.0
```

```bash
python3 -m venv /opt/portos/releases/0.1.0/venv && /opt/portos/releases/0.1.0/venv/bin/pip install --no-index --find-links /opt/portos/releases/0.1.0/wheels portos-agent
```

```bash
touch /opt/portos/releases/0.1.0/.portos-complete && ln -sfn 0.1.0 /opt/portos/releases/current && ln -sfn releases/current/venv /opt/portos/venv && ln -sfn releases/current/bin /opt/portos/bin
```

```bash
chown -R portos:portos /opt/portos/releases /opt/portos/apps
```

Then copy `scripts.example.json` to `/etc/portos/scripts.json` and edit it, put the public signing key in
`/etc/portos/release-signing.pub.pem`, install [50-portos.rules](50-portos.rules) into
`/etc/polkit-1/rules.d/`, and add the `portos` user to the `audio` group.

The `portos` user owns the releases folder so it can update itself. That is the trade-off of an agent
that installs its own updates: the signature check is what stops a tampered release, so keep the private
key off the device.

## The PLC driver

`plc-command` ships with no way to move a machine. The interface and rules are in
[plc_drivers.py](plc_drivers.py): `send(command, timeout_s)` returns `{"accepted": true, ...}` only after
the controller acknowledged the command. Put your driver in `/etc/portos/drivers/` and set
`"plc": {"driver": "my_module:MyDriver", ...}`. Until then, use `"driver": "file"` on a bench to see what
the agent would send. A software estop is a stop request. It never replaces the hard-wired emergency stop.

## Speech

`say` needs Piper (`tts.piper`) and a voice, for example `en_US-amy-medium.onnx` with its `.onnx.json`,
in `tts.voices_dir`. Neither is bundled: each voice is about 60 MB to download. Volume is applied in
software from `tts.volume_pct` or `--volume`.

## Tests

`python -m pytest -q tests/test_scripts.py` from `agent/` runs every script as a subprocess against
temporary folders, with stub piper, aplay and systemctl. The real `openssl` is used when on PATH.
`PORTOS_SLOW_TESTS=1` adds the full OTA build: a real venv and a real offline `pip install` of the agent
wheel. Set `PORTOS_TEST_WHEEL` to a built wheel if `pip wheel` cannot run offline on your machine.

**Checked:** Windows 11 with Python 3.11, and Ubuntu 24.04 (WSL) with Python 3.12 and OpenSSL 3.0.
**Not checked:** the GenMachine itself, real Piper and aplay, a real PLC, the polkit rule, and the systemd unit.
