name: Security Label Validation & PR Security Checks

on:
  issues:
    types: [opened, labeled, unlabeled, reopened, edited]
  pull_request:
    branches: [main, master]

permissions:
  contents: read
  issues: write
  security-events: write

jobs:
  validate-issue-labels:
    if: github.event_name == 'issues'
    runs-on: ubuntu-latest
    steps:
      - name: Validate labels on issue
        uses: actions/github-script@v7
        with:
          script: |
            const issue = context.payload.issue;
            const labels = (issue.labels || []).map((l) => l.name);
            const errors = [];

            if (labels.length === 0) {
              errors.push("At least one label is required on this issue.");
            }

            const hasSecurity = labels.includes("security");
            const sevLabels = labels.filter((l) => l.startsWith("sev:"));
            const typeLabels = labels.filter((l) => l.startsWith("type:"));
            const statusLabels = labels.filter((l) => l.startsWith("status:"));

            const allowedSev = new Set(["sev:critical", "sev:high", "sev:medium", "sev:low"]);
            const allowedType = new Set(["type:advisory", "type:secret-leak", "type:vuln-fix"]);
            const allowedStatus = new Set([
              "status:triage",
              "status:in-progress",
              "status:blocked",
              "status:verified",
            ]);

            for (const s of sevLabels) {
              if (!allowedSev.has(s)) errors.push(`Unknown severity label: \`${s}\``);
            }
            for (const t of typeLabels) {
              if (!allowedType.has(t)) errors.push(`Unknown type label: \`${t}\``);
            }
            for (const st of statusLabels) {
              if (!allowedStatus.has(st)) errors.push(`Unknown status label: \`${st}\``);
            }

            if (hasSecurity) {
              if (sevLabels.length !== 1) {
                errors.push("Issues with \`security\` must have **exactly one** \`sev:*\` label.");
              }
              if (statusLabels.length !== 1) {
                errors.push("Issues with \`security\` must have **exactly one** \`status:*\` label.");
              }
              if (typeLabels.length > 1) {
                errors.push("Issues with \`security\` should have **at most one** \`type:*\` label.");
              }
            } else if (sevLabels.length > 0 || typeLabels.length > 0 || statusLabels.length > 0) {
              errors.push("Namespace labels (\`sev:*\`, \`type:*\`, \`status:*\`) require the \`security\` label.");
            }

            const marker = "<!-- security-label-validation -->";
            const existingComments = await github.rest.issues.listComments({
              owner: context.repo.owner,
              repo: context.repo.repo,
              issue_number: issue.number,
            });
            const botComment = existingComments.data.find(
              (c) => c.user?.type === "Bot" && c.body?.includes(marker)
            );

            if (errors.length === 0) {
              if (botComment) {
                await github.rest.issues.deleteComment({
                  owner: context.repo.owner,
                  repo: context.repo.repo,
                  comment_id: botComment.id,
                });
              }
              return;
            }

            const body = [
              marker,
              "### Label Validation Failed",
              "",
              ...errors.map((e) => `- ${e}`),
              "",
              "Expected `security` namespace format: `security`, one `sev:*` (`sev:critical` | `sev:high` | `sev:medium` | `sev:low`), and one `status:*` (`status:triage` | `status:in-progress` | `status:blocked` | `status:verified`).",
            ].join("\n");

            if (botComment) {
              await github.rest.issues.updateComment({
                owner: context.repo.owner,
                repo: context.repo.repo,
                comment_id: botComment.id,
                body,
              });
            } else {
              await github.rest.issues.createComment({
                owner: context.repo.owner,
                repo: context.repo.repo,
                issue_number: issue.number,
                body,
              });
            }

            core.setFailed(`Issue #${issue.number} failed label validation.`);

  pr-security-scans:
    if: github.event_name == 'pull_request'
    runs-on: ubuntu-latest
    steps:
      - name: Checkout repository with full history
        uses: actions/checkout@v4
        with:
          fetch-depth: 0

      - name: Run Gitleaks secret scan
        uses: gitleaks/gitleaks-action@v2
        env:
          GITHUB_TOKEN: ${{ secrets.GITHUB_TOKEN }}
          GITLEAKS_ENABLE_UPLOAD_SARIF: "false"

      - name: Install and run Betterleaks scan
        run: |
          set -euo pipefail
          curl -sSfL https://raw.githubusercontent.com/betterleaks/betterleaks/main/install.sh | sh -s -- -b /usr/local/bin || {
            echo "Betterleaks installer unavailable; verify binary or release URL in runner image."
            exit 1
          }
          betterleaks detect --source . --redact

      - name: Run Semgrep SAST scan
        uses: semgrep/semgrep-action@v1
        with:
          config: p/ci
          generateSarif: "1"
          sarifFile: semgrep.sarif

      - name: Upload Semgrep SARIF to GitHub Code Scanning
        if: always()
        uses: github/codeql-action/upload-sarif@v3
        with:
          sarif_file: semgrep.sarif
security#B60205[package]
name = "candle-grad-example"
version = "0.1.0"
edition = "2021"

[dependencies]
candle-core = "0.9.1"
0.1.
0.9.
use candle_core::{Device, Result, Tensor, Var};

fn main() -> Result<()> {
    let device = Device::Cpu;

    // Synthetic training data: true y = 3.0 * x + 2.0
    let x = Tensor::new(&[1.0f32, 2.0, 3.0, 4.0], &device)?;
    let target = Tensor::new(&[5.0f32, 8.0, 11.0, 14.0], &device)?;

    // Learnable parameters wrapped in Var (mutable tensor storage)
    let w = Var::new(0.0f32, &device)?;
    let b = Var::new(0.0f32, &device)?;

    let lr = 0.05f64;

    for step in 0..=100 {
        // Forward pass: w.as_tensor() participates in the autograd graph
        let pred = (x.broadcast_mul(w.as_tensor())?)?.broadcast_add(b.as_tensor())?;
        let diff = (&pred - &target)?;
        let loss = diff.sqr()?.mean_all()?;

        // Compute gradients with respect to all reachable Vars
        let grads = loss.backward()?;

        if step % 20 == 0 {
            let loss_val = loss.to_scalar::<f32>()?;
            let w_val = w.as_tensor().to_scalar::<f32>()?;
            let b_val = b.as_tensor().to_scalar::<f32>()?;
            println!(
                "step {step:3}: loss={loss_val:.6}, w={w_val:.4}, b={b_val:.4}"
            );
        }

        // Manual SGD update on the underlying Var tensors
        if let Some(grad_w) = grads.get(&w) {
            w.set(&w.as_tensor().sub(&(grad_w * lr)?)?)?;
        }
        if let Some(grad_b) = grads.get(&b) {
            b.set(&b.as_tensor().sub(&(grad_b * lr)?)?)?;
        }
    }

    Ok(())
}
3.
2.use candle_core::{Device, Result, Tensor, Var};

fn main() -> Result<()> {
    let device = Device::Cpu;

    // Synthetic training data: true y = 3.0 * x + 2.0
    let x = Tensor::new(&[1.0f32, 2.0, 3.0, 4.0], &device)?;
    let target = Tensor::new(&[5.0f32, 8.0, 11.0, 14.0], &device)?;

    // Learnable parameters wrapped in Var (mutable tensor storage)
    let w = Var::new(0.0f32, &device)?;
    let b = Var::new(0.0f32, &device)?;

    let lr = 0.05f64;

    for step in 0..=100 {
        // Forward pass: w.as_tensor() participates in the autograd graph
        let pred = (x.broadcast_mul(w.as_tensor())?)?.broadcast_add(b.as_tensor())?;
        let diff = (&pred - &target)?;
        let loss = diff.sqr()?.mean_all()?;

        // Compute gradients with respect to all reachable Vars
        let grads = loss.backward()?;

        if step % 20 == 0 {
            let loss_val = loss.to_scalar::<f32>()?;
            let w_val = w.as_tensor().to_scalar::<f32>()?;
            let b_val = b.as_tensor().to_scalar::<f32>()?;
            println!(
                "step {step:3}: loss={loss_val:.6}, w={w_val:.4}, b={b_val:.4}"
            );
        }

        // Manual SGD update on the underlying Var tensors
        if let Some(grad_w) = grads.get(&w) {
            w.set(&w.as_tensor().sub(&(grad_w * lr)?)?)?;
        }
        if let Some(grad_b) = grads.get(&b) {
            b.set(&b.as_tensor().sub(&(grad_b * lr)?)?)?;
        }
    }

    Ok(())
}
[package]
name = "candle-grad-example"
version = "0.1.0"
edition = "2021"

[dependencies]
candle-core = "0.9.1"
ma.PHONY: telagard-addons

telagard-addons: test
	@set -euo pipefail; \
	$(enforce_readonly_staging); \
	python3 "$(WORKSPACE)/telagard/ingest.py"; \
	python3 "$(WORKSPACE)/telagard/addons/indicator_classifier.py"; \
	$(scan_git_secrets); \
	$(enforce_readonly_staging)
ingest.py
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SECRET_PATTERNS = [
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b"),
    re.compile(r"\bghp_[0-9A-Za-z]{36}\b"),
    re.compile(r"\bgithub_pat_[0-9A-Za-z_]{22,}\b"),
    re.compile(r"(?i)\b(bearer|token|password|secret|api[_-]?key)\s*[:=]\s*[^\s,;]+"),
]


def scrub(text: str) -> str:
    out = text
    for pat in SECRET_PATTERNS:
        out = pat.sub("[REDACTED:SECRET]", out)
    return out


def staging_is_readonly(staging_dir: Path) -> bool:
    if not staging_dir.exists():
        return True
    for root, dirs, files in os.walk(staging_dir):
        for entry in files + dirs:
            mode = (Path(root) / entry).stat().st_mode
            if mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH):
                return False
    return not bool(staging_dir.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def build_summary(events_path: Path, staging_dir: Path) -> dict[str, Any]:
    channel_counts: Counter[str] = Counter()
    indicator_counts: Counter[tuple[str, str]] = Counter()
    total_events = 0

    if events_path.exists():
        for line in events_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            total_events += 1
            channel = scrub(str(rec.get("channel", "unknown")))
            channel_counts[channel] += 1
            for ind in rec.get("indicators", []):
                kind = scrub(str(ind.get("kind", "unknown")))
                val = scrub(str(ind.get("value", "")))
                indicator_counts[(kind, val)] += 1

    top_indicators = [
        {"kind": kind, "value": val, "seen_count": count}
        for (kind, val), count in sorted(indicator_counts.items(), key=lambda item: (-item[1], item[0][0], item[0][1]))
    ]

    payload_core = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "entity": "WK Precision Enterprise LLC",
        "staging_readonly": staging_is_readonly(staging_dir),
        "total_events": total_events,
        "by_channel": dict(sorted(channel_counts.items())),
        "indicators": top_indicators,
    }
    digest = hashlib.sha256(
        json.dumps(payload_core, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {"summary_sha256": digest, **payload_core}


def run(workspace: Path = Path("/home/re1Lucky365/master-hub")) -> Path:
    events_path = workspace / "telagard" / "events.jsonl"
    staging_dir = workspace / "resurface_staging"
    out_file = workspace / "telagard" / "outbox" / "indicator_summary.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    summary = build_summary(events_path, staging_dir)
    out_file.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out_file


if __name__ == "__main__":
    written = run()
    print(f"Wrote {written}")
0
set -euo pipefail
WS="/home/re1Lucky365/master-hub"
cd "$WS"

if [ -d "$WS/resurface_staging" ]; then
  chmod -R a-w "$WS/resurface_staging"
fi

make -C "$WS" test WORKSPACE="$WS"

if [ -d "$WS/resurface_staging" ]; then
  chmod -R a-w "$WS/resurface_staging"
  test -z "$(git -C "$WS" status --porcelain -- resurface_staging)"
  if find "$WS/resurface_staging" -type f -perm /222 | grep -q .; then
    echo "FAIL: writable file detected inside resurface_staging"
    exit 1
  fi
  echo "PASS: resurface_staging is read-only with zero working-tree changes."
fi

git -C "$WS" status --short
1
set -euo pipefail
WS="/home/re1Lucky365/master-hub"
LEDGER_OUT="$WS/telagard/events.jsonl"

# First run populates initial records; second run verifies deduplication
python3 "$WS/telagard/ingest.py"
python3 "$WS/telagard/ingest.py"

# 1. Verify every non-empty line is valid JSON with a unique 64-char hex record_id
python3 - "$LEDGER_OUT" <<'PY'
import json
import re
import sys
from pathlib import Path

path = Path(sys.argv[1])
assert path.is_file(), f"Missing {path}"
lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
assert len(lines) >= 2, "Expected at least 2 records in events.jsonl"

seen_ids = set()
hex64 = re.compile(r"^[0-9a-f]{64}$")
for idx, line in enumerate(lines, start=1):
    obj = json.loads(line)
    rid = obj.get("record_id", "")
    assert hex64.match(rid), f"Line {idx} has invalid record_id: {rid}"
    assert rid not in seen_ids, f"Duplicate record_id found on line {idx}: {rid}"
    seen_ids.add(rid)

print(f"Verified {len(lines)} unique JSONL records in {path}.")
PY

# 2. Verify zero secret or private-key strings exist in telagard/events.jsonl
if grep -nE -- '(BEGIN (RSA|EC|OPENSSH|PGP|DSA) PRIVATE KEY|AKIA[0-9A-Z]{16}|xox[baprs]-[0-9A-Za-z-]{10,}|ghp_[0-9A-Za-z]{36}|github_pat_[0-9A-Za-z_]{22,})' "$LEDGER_OUT"; then
  echo "FAIL: secret or key marker found in $LEDGER_OUT"
  exit 1
fi
echo "PASS: zero secret markers found in $LEDGER_OUT"
set -euo pipefail
WS="/home/re1Lucky365/master-hub"

mkdir -p "$WS/telagard/schemas" "$WS/telagard/outbox"

cat <<'EOF' > "$WS/telagard/schemas/telagard_event.schema.json"
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://wkprecision.local/schemas/telagard-event.schema.json",
  "title": "Telagard Normalized Event & Indicator Record",
  "type": "object",
  "additionalProperties": false,
  "required": [
    "record_id",
    "observed_at_utc",
    "observed_epoch_ms",
    "tz_offset_seconds",
    "channel",
    "source_host",
    "entity",
    "summary",
    "indicators",
    "staging_readonly"
  ],
  "properties": {
    "record_id": {
      "type": "string",
      "pattern": "^[0-9a-f]{64}$"
    },
    "observed_at_utc": {
      "type": "string",
      "format": "date-time"
    },
    "observed_epoch_ms": {
      "type": "integer",
      "minimum": 0
    },
    "tz_offset_seconds": {
      "type": "integer",
      "minimum": -43200,
      "maximum": 50400
    },
    "channel": {
      "type": "string",
      "enum": [
        "sms_outreach",
        "device_diag",
        "repo_audit",
        "cloud_triage",
        "incident_log",
        "network_guard"
      ]
    },
    "source_host": {
      "type": "string",
      "minLength": 1,
      "maxLength": 128
    },
    "entity": {
      "type": "string",
      "minLength": 1,
      "maxLength": 128
    },
    "summary": {
      "type": "string",
      "minLength": 1,
      "maxLength": 1024
    },
    "indicators": {
      "type": "array",
      "items": {
        "type": "object",
        "additionalProperties": false,
        "required": ["kind", "value", "action"],
        "properties": {
          "kind": {
            "type": "string",
            "enum": [
              "phone",
              "handle",
              "url",
              "domain",
              "ip",
              "sha256",
              "advisory_id"
            ]
          },
          "value": {
            "type": "string",
            "maxLength": 256
          },
          "action": {
            "type": "string",
            "maxLength": 128
          }
        }
      }
    },
    "staging_readonly": {
      "type": "boolean"
    }
  }
}
EOF

cat <<'EOF' > "$WS/telagard/ingest.py"
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SECRET_PATTERNS = [
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b"),
    re.compile(r"\bghp_[0-9A-Za-z]{36}\b"),
    re.compile(r"\bgithub_pat_[0-9A-Za-z_]{22,}\b"),
    re.compile(r"(?i)\b(bearer|token|password|secret|api[_-]?key)\s*[:=]\s*[^\s,;]+"),
]

ALLOWED_CHANNELS = {
    "sms_outreach",
    "device_diag",
    "repo_audit",
    "cloud_triage",
    "incident_log",
    "network_guard",
}

ALLOWED_INDICATOR_KINDS = {
    "phone",
    "handle",
    "url",
    "domain",
    "ip",
    "sha256",
    "advisory_id",
}

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def scrub_text(value: str) -> str:
    out = value
    for pat in SECRET_PATTERNS:
        out = pat.sub("[REDACTED:SECRET]", out)
    return out


def compute_record_id(core_payload: dict[str, Any]) -> str:
    canonical = json.dumps(core_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def is_staging_readonly(staging_dir: Path) -> bool:
    if not staging_dir.exists():
        return True
    for root, dirs, files in os.walk(staging_dir):
        for name in files + dirs:
            mode = (Path(root) / name).stat().st_mode
            if mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH):
                return False
    return not bool(staging_dir.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def validate_record(record: dict[str, Any]) -> None:
    expected_keys = {
        "record_id",
        "observed_at_utc",
        "observed_epoch_ms",
        "tz_offset_seconds",
        "channel",
        "source_host",
        "entity",
        "summary",
        "indicators",
        "staging_readonly",
    }
    if set(record.keys()) != expected_keys:
        raise ValueError(f"Record keys mismatch: {sorted(record.keys())}")
    if not HEX64_RE.match(str(record["record_id"])):
        raise ValueError("Invalid record_id SHA-256 format")
    if not isinstance(record["observed_epoch_ms"], int) or record["observed_epoch_ms"] < 0:
        raise ValueError("Invalid observed_epoch_ms")
    if not isinstance(record["tz_offset_seconds"], int) or not (-43200 <= record["tz_offset_seconds"] <= 50400):
        raise ValueError("Invalid tz_offset_seconds")
    if record["channel"] not in ALLOWED_CHANNELS:
        raise ValueError(f"Unsupported channel: {record['channel']}")
    for field in ("source_host", "entity", "summary"):
        val = record[field]
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"Missing required string field: {field}")
    if not isinstance(record["indicators"], list):
        raise ValueError("indicators must be a list")
    for item in record["indicators"]:
        if set(item.keys()) != {"kind", "value", "action"}:
            raise ValueError(f"Invalid indicator keys: {sorted(item.keys())}")
        if item["kind"] not in ALLOWED_INDICATOR_KINDS:
            raise ValueError(f"Unsupported indicator kind: {item['kind']}")
        for ikey in ("kind", "value", "action"):
            if not isinstance(item[ikey], str) or len(item[ikey]) > 256:
                raise ValueError(f"Invalid indicator value for {ikey}")
    if not isinstance(record["staging_readonly"], bool):
        raise ValueError("staging_readonly must be boolean")


def build_telagard_record(
    *,
    channel: str,
    source_host: str,
    entity: str,
    summary: str,
    indicators: list[dict[str, str]],
    staging_readonly: bool,
    tz_offset_seconds: int = -21600,
    observed_at: datetime | None = None,
) -> dict[str, Any]:
    dt = (observed_at or datetime.now(timezone.utc)).astimezone(timezone.utc)
    core = {
        "observed_at_utc": dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "observed_epoch_ms": int(dt.timestamp() * 1000),
        "tz_offset_seconds": int(tz_offset_seconds),
        "channel": scrub_text(channel),
        "source_host": scrub_text(source_host),
        "entity": scrub_text(entity),
        "summary": scrub_text(summary),
        "indicators": [
            {
                "kind": scrub_text(item["kind"]),
                "value": scrub_text(item["value"]),
                "action": scrub_text(item["action"]),
            }
            for item in indicators
        ],
        "staging_readonly": bool(staging_readonly),
    }
    record = {"record_id": compute_record_id(core), **core}
    validate_record(record)
    return record


def append_deduplicated(records: list[dict[str, Any]], store_path: Path) -> tuple[int, int]:
    store_path.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    if store_path.exists():
        for line in store_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            existing = json.loads(line)
            validate_record(existing)
            seen.add(existing["record_id"])

    added = 0
    skipped = 0
    with store_path.open("a", encoding="utf-8") as fh:
        for rec in records:
            validate_record(rec)
            rid = rec["record_id"]
            if rid in seen:
                skipped += 1
                continue
            seen.add(rid)
            fh.write(json.dumps(rec, sort_keys=True, separators=(",", ":")) + "\n")
            added += 1
    return added, skipped


if __name__ == "__main__":
    ws = Path("/home/re1Lucky365/master-hub")
    readonly_ok = is_staging_readonly(ws / "resurface_staging")
    initial_records = [
        build_telagard_record(
            channel="sms_outreach",
            source_host="SM-S711U",
            entity="WK Precision Enterprise LLC",
            summary="Unsolicited commercial lending outreach addressed to third party regarding towing.",
            indicators=[{"kind": "phone", "value": "(844) 908-4415", "action": "blocked_and_reported_spam"}],
            staging_readonly=readonly_ok,
            observed_at=datetime(2026, 12, 8, 21, 22, 0, tzinfo=timezone.utc),
        ),
        build_telagard_record(
            channel="device_diag",
            source_host="SM-S711U",
            entity="WK Precision Enterprise LLC",
            summary="Android 10 / Chrome 160 diagnostic snapshot normalized with reduced UA and CST offset.",
            indicators=[{"kind": "url", "value": "https://safety.google/intl/en_us/products/#android", "action": "verified_snapshot"}],
            staging_readonly=readonly_ok,
            observed_at=datetime(2026, 12, 8, 21, 26, 0, tzinfo=timezone.utc),
        ),
    ]
    added, skipped = append_deduplicated(initial_records, ws / "telagard" / "events.jsonl")
    print(
        f"Telagard ingest complete: added={added}, skipped_duplicates={skipped}, "
        f"staging_readonly={readonly_ok}, out={ws / 'telagard' / 'events.jsonl'}"
    )
EOF
https://json-schema.org/draft/2020-12/schema
https://wkprecision.local/schemas/telagard-event.schema.jsonhttps://json-schema.org/draft/2020-12/schema
0
set -euo pipefail
WS="/home/re1Lucky365/master-hub"
chmod -R a-w "$WS/resurface_staging" 2>/dev/null || true
test -z "$(git -C "$WS" status --porcelain -- resurface_staging)"
python3 "$WS/telagard/ingest.py"
make -C "$WS" test WORKSPACE="$WS"
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SECRET_PATTERNS = [
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b"),
    re.compile(r"\bghp_[0-9A-Za-z]{36}\b"),
    re.compile(r"\bgithub_pat_[0-9A-Za-z_]{22,}\b"),
    re.compile(r"(?i)\b(bearer|token|password|secret|api[_-]?key)\s*[:=]\s*[^\s,;]+"),
]


def scrub_text(value: str) -> str:
    out = value
    for pat in SECRET_PATTERNS:
        out = pat.sub("[REDACTED:SECRET]", out)
    return out


def compute_record_id(core_payload: dict[str, Any]) -> str:
    canonical = json.dumps(core_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def is_staging_readonly(staging_dir: Path) -> bool:
    if not staging_dir.exists():
        return True
    for root, dirs, files in os.walk(staging_dir):
        for name in files + dirs:
            mode = (Path(root) / name).stat().st_mode
            if mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH):
                return False
    return not bool(staging_dir.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def build_telagard_record(
    *,
    channel: str,
    source_host: str,
    entity: str,
    summary: str,
    indicators: list[dict[str, str]],
    staging_readonly: bool,
    tz_offset_seconds: int = -21600,
    observed_at: datetime | None = None,
) -> dict[str, Any]:
    dt = (observed_at or datetime.now(timezone.utc)).astimezone(timezone.utc)
    core = {
        "observed_at_utc": dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "observed_epoch_ms": int(dt.timestamp() * 1000),
        "tz_offset_seconds": int(tz_offset_seconds),
        "channel": scrub_text(channel),
        "source_host": scrub_text(source_host),
        "entity": scrub_text(entity),
        "summary": scrub_text(summary),
        "indicators": [
            {
                "kind": scrub_text(item["kind"]),
                "value": scrub_text(item["value"]),
                "action": scrub_text(item["action"]),
            }
            for item in indicators
        ],
        "staging_readonly": bool(staging_readonly),
    }
    return {"record_id": compute_record_id(core), **core}


def append_deduplicated(records: list[dict[str, Any]], store_path: Path) -> int:
    store_path.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    if store_path.exists():
        for line in store_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if "record_id" in obj:
                seen.add(obj["record_id"])

    added = 0
    with store_path.open("a", encoding="utf-8") as fh:
        for rec in records:
            rid = rec["record_id"]
            if rid in seen:
                continue
            seen.add(rid)
            fh.write(json.dumps(rec, sort_keys=True) + "\n")
            added += 1
    return added


if __name__ == "__main__":
    ws = Path("/home/re1Lucky365/master-hub")
    readonly_ok = is_staging_readonly(ws / "resurface_staging")
    initial_records = [
        build_telagard_record(
            channel="sms_outreach",
            source_host="SM-S711U",
            entity="WK Precision Enterprise LLC",
            summary="Unsolicited commercial lending outreach addressed to third party regarding towing.",
            indicators=[{"kind": "phone", "value": "(844) 908-4415", "action": "blocked_and_reported_spam"}],
            staging_readonly=readonly_ok,
            observed_at=datetime(2026, 12, 8, 21, 22, 0, tzinfo=timezone.utc),
        ),
        build_telagard_record(
            channel="device_diag",
            source_host="SM-S711U",
            entity="WK Precision Enterprise LLC",
            summary="Android 10 / Chrome 160 diagnostic snapshot normalized with reduced UA and CST offset.",
            indicators=[{"kind": "url", "value": "https://safety.google/intl/en_us/products/#android", "action": "verified_snapshot"}],
            staging_readonly=readonly_ok,
            observed_at=datetime(2026, 12, 8, 21, 26, 0, tzinfo=timezone.utc),
        ),
    ]
    inserted = append_deduplicated(initial_records, ws / "telagard" / "events.jsonl")
    print(f"Telagard ingest complete: {inserted} new record(s) written (staging_readonly={readonly_ok}).")
no
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://wkprecision.local/schemas/telagard-event.schema.json",
  "title": "Telagard Normalized Event & Indicator Record",
  "type": "ore1Lucky365@gmail.comingest.pyhttps://json-schema.org/draft/2020-12/schema01234567892026-12-08T21:26:00Z{
  "seq": 1,
  "timestamp_utc": "2026-12-08T21:26:00Z",
  "actor": "re1Lucky365",
  "entity": "WK Precision Enterprise LLC",
  "event_type": "monitoring_pipeline_checkpoint",
  "staging_mode": "read_only_a_minus_w",
  "secrets_present": false,
  "artifact_sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
  "prev_hash": "0000000000000000000000000000000000000000000000000000000000000000",
  "hash": "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210"
}
{
  "incident_id": "INC-20261208-01",
  "prepared_by": "Robert Edward Evans",
  "organization": "WK Precision Enterprise LLC",
  "timezone_baseline": "UTC",
  "local_timezone": "America/Chicago",
  "evidence_source": "resurface_staging (read-only)",
  "timeline": [
    {
      "timestamp_utc": "2026-12-08T21:22:00Z",
      "source": "SM-S711U / SMS",
      "observation": "Unsolicited commercial lending outreach received from toll-free number.",
      "artifact_ref": "1000041347.jpg",
      "status": "Logged & Blocked"
    }
  ],
  "indicators": [
    {
      "type": "phone_toll_free",
      "value": "(844) 908-4415",
      "first_seen_utc": "2026-12-08T21:22:00Z",
      "notes": "Unsolicited business loan outreach; blocked/reported without reply."
    }
  ]
}
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SECRET_PATTERNS = [
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b"),
    re.compile(r"\bghp_[0-9A-Za-z]{36}\b"),
    re.compile(r"\bgithub_pat_[0-9A-Za-z_]{22,}\b"),
]


def scrub_secrets(text: str) -> str:
    cleaned = text
    for pattern in SECRET_PATTERNS:
        cleaned = pattern.sub("[REDACTED:SECRET]", cleaned)
    return cleaned


def canonical_record_id(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def build_snapshot(
    *,
    source_system: str,
    platform: str,
    target_url: str,
    tz_offset_seconds: int = -21600,
    user_agent_reduced: str = "",
    indicators: list[dict[str, Any]] | None = None,
    observed_at: datetime | None = None,
) -> dict[str, Any]:
    dt = (observed_at or datetime.now(timezone.utc)).astimezone(timezone.utc)
    epoch_ms = int(dt.timestamp() * 1000)
    iso_utc = dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    sanitized_indicators = []
    for item in indicators or []:
        sanitized_indicators.append(
            {
                "kind": str(item["kind"]),
                "value": scrub_secrets(str(item["value"])),
                "redacted": bool(item.get("redacted", True)),
            }
        )

    core = {
        "observed_at_utc": iso_utc,
        "observed_epoch_ms": epoch_ms,
        "tz_offset_seconds": int(tz_offset_seconds),
        "source_system": scrub_secrets(source_system),
        "platform": platform,
        "user_agent_reduced": scrub_secrets(user_agent_reduced),
        "target_url": target_url,
        "sanitized_indicators": sanitized_indicators,
    }
    record_id = canonical_record_id(core)
    return {"record_id": record_id, **core}


def write_deduplicated_jsonl(records: list[dict[str, Any]], out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            existing = json.loads(line)
            if "record_id" in existing:
                seen.add(existing["record_id"])

    written = 0
    with out_path.open("a", encoding="utf-8") as fh:
        for rec in records:
            rid = rec["record_id"]
            if rid in seen:
                continue
            seen.add(rid)
            fh.write(json.dumps(rec, sort_keys=True) + "\n")
            written += 1
    return written


if __name__ == "__main__":
    sample = build_snapshot(
        source_system="master-hub-monitor",
        platform="android",
        target_url="https://safety.google/intl/en_us/products/#android",
        tz_offset_seconds=-21600,
        user_agent_reduced="Mozilla/5.0 (Linux; Android 10; K) Chrome/160.0.0.0 Mobile Safari/537.36",
        indicators=[{"kind": "phone", "value": "(844) 908-4415", "redacted": False}],
    )
    count = write_deduplicated_jsonl([sample], Path("/tmp/normalized_snapshots.jsonl"))
    print(f"Wrote {count} unique snapshot record(s) to /tmp/normalized_snapshots.jsonl")
set -euo pipefail
WS="/home/re1Lucky365/master-hub"
chmod -R a-w "$WS/resurface_staging" 2>/dev/null || true
test -z "$(git -C "$WS" status --porcelain -- resurface_staging)"
make -C "$WS" test WORKSPACE="$WS"
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://wkprecision.local/schemas/telagard-event.schema.json",
  "title": "Telagard Normalized Event & Indicator Record",
  "type": "object",
  "additionalProperties": false,
  "required": [
    "record_id",
    "observed_at_utc",
    "observed_epoch_ms",
    "tz_offset_seconds",
    "channel",
    "source_host",
    "entity",
    "summary",
    "indicators",
    "staging_readonly"
  ],
  "properties": {
    "record_id": {
      "type": "string",
      "pattern": "^[0-9a-f]{64}$"
    },
    "observed_at_utc": {
      "type": "string",
      "format": "date-time"
    },
    "observed_epoch_ms": {
      "type": "integer",
      "minimum": 0
    },
    "tz_offset_seconds": {
      "type": "integer",
      "minimum": -43200,
      "maximum": 50400
    },
    "channel": {
      "type": "string",
      "enum": ["sms_outreach", "device_diag", "repo_audit", "cloud_triage", "incident_log", "network_guard"]
    },
    "source_host": {
      "type": "string",
      "minLength": 1,
      "maxLength": 128
    },
    "entity": {
      "type": "string",
      "minLength": 1,
      "maxLength": 128
    },
    "summary": {
      "type": "string",
      "minLength": 1,
      "maxLength": 1024
    },
    "indicators": {
      "type": "array",
      "items": {
        "type": "object",
        "additionalProperties": false,
        "required": ["kind", "value", "action"],
        "properties": {
          "kind": {
            "type": "string",
            "enum": ["phone", "handle", "url", "domain", "ip", "sha256", "advisory_id"]
          },
          "value": {
            "type": "string",
            "maxLength": 256
          },
          "action": {
            "type": "string",
            "maxLength": 128
          }
        }
      }
    },
    "staging_readonly": {
      "type": "boolean"
    }
  }
}
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SECRET_PATTERNS = [
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b"),
    re.compile(r"\bghp_[0-9A-Za-z]{36}\b"),
    re.compile(r"\bgithub_pat_[0-9A-Za-z_]{22,}\b"),
    re.compile(r"(?i)\b(bearer|token|password|secret|api[_-]?key)\s*[:=]\s*[^\s,;]+"),
]


def scrub_text(value: str) -> str:
    out = value
    for pat in SECRET_PATTERNS:
        out = pat.sub("[REDACTED:SECRET]", out)
    return out


def compute_record_id(core_payload: dict[str, Any]) -> str:
    canonical = json.dumps(core_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def is_staging_readonly(staging_dir: Path) -> bool:
    if not staging_dir.exists():
        return True
    for root, dirs, files in os.walk(staging_dir):
        for name in files + dirs:
            mode = (Path(root) / name).stat().st_mode
            if mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH):
                return False
    return not bool(staging_dir.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def build_telagard_record(
    *,
    channel: str,
    source_host: str,
    entity: str,
    summary: str,
    indicators: list[dict[str, str]],
    staging_readonly: bool,
    tz_offset_seconds: int = -21600,
    observed_at: datetime | None = None,
) -> dict[str, Any]:
    dt = (observed_at or datetime.now(timezone.utc)).astimezone(timezone.utc)
    core = {
        "observed_at_utc": dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "observed_epoch_ms": int(dt.timestamp() * 1000),
        "tz_offset_seconds": int(tz_offset_seconds),
        "channel": scrub_text(channel),
        "source_host": scrub_text(source_host),
        "entity": scrub_text(entity),
        "summary": scrub_text(summary),
        "indicators": [
            {
                "kind": scrub_text(item["kind"]),
                "value": scrub_text(item["value"]),
                "action": scrub_text(item["action"]),
            }
            for item in indicators
        ],
        "staging_readonly": bool(staging_readonly),
    }
    return {"record_id": compute_record_id(core), **core}


def append_deduplicated(records: list[dict[str, Any]], store_path: Path) -> int:
    store_path.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    if store_path.exists():
        for line in store_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if "record_id" in obj:
                seen.add(obj["record_id"])

    added = 0
    with store_path.open("a", encoding="utf-8") as fh:
        for rec in records:
            rid = rec["record_id"]
            if rid in seen:
                continue
            seen.add(rid)
            fh.write(json.dumps(rec, sort_keys=True) + "\n")
            added += 1
    return added


if __name__ == "__main__":
    ws = Path("/home/re1Lucky365/master-hub")
    readonly_ok = is_staging_readonly(ws / "resurface_staging")
    initial_records = [
        build_telagard_record(
            channel="sms_outreach",
            source_host="SM-S711U",
            entity="WK Precision Enterprise LLC",
            summary="Unsolicited commercial lending outreach addressed to third party regarding towing.",
            indicators=[{"kind": "phone", "value": "(844) 908-4415", "action": "blocked_and_reported_spam"}],
            staging_readonly=readonly_ok,
            observed_at=datetime(2026, 12, 8, 21, 22, 0, tzinfo=timezone.utc),
        ),
        build_telagard_record(
            channel="device_diag",
            source_host="SM-S711U",
            entity="WK Precision Enterprise LLC",
            summary="Android 10 / Chrome 160 diagnostic snapshot normalized with reduced UA and CST offset.",
            indicators=[{"kind": "url", "value": "https://safety.google/intl/en_us/products/#android", "action": "verified_snapshot"}],
            staging_readonly=readonly_ok,
            observed_at=datetime(2026, 12, 8, 21, 26, 0, tzinfo=timezone.utc),
        ),
    ]
    inserted = append_deduplicated(initial_records, ws / "telagard" / "events.jsonl")
    print(f"Telagard ingest complete: {inserted} new record(s) written (staging_readonly={readonly_ok}).")
https://wkprecision.local/schemas/telagard-event.schema.jsonset -euo pipefail
WS="/home/re1Lucky365/master-hub"

mkdir -p "$WS/telagard/schemas" "$WS/telagard/outbox"

cat <<'EOF' > "$WS/telagard/schemas/telagard_event.schema.json"
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://wkprecision.local/schemas/telagard-event.schema.json",
  "title": "Telagard Normalized Event & Indicator Record",
  "type": "object",
  "additionalProperties": false,
  "required": [
    "record_id",
    "observed_at_utc",
    "observed_epoch_ms",
    "tz_offset_seconds",
    "channel",
    "source_host",
    "entity",
    "summary",
    "indicators",
    "staging_readonly"
  ],
  "properties": {
    "record_id": {
      "type": "string",
      "pattern": "^[0-9a-f]{64}$"
    },
    "observed_at_utc": {
      "type": "string",
      "format": "date-time"
    },
    "observed_epoch_ms": {
      "type": "integer",
      "minimum": 0
    },
    "tz_offset_seconds": {
      "type": "integer",
      "minimum": -43200,
      "maximum": 50400
    },
    "channel": {
      "type": "string",
      "enum": [
        "sms_outreach",
        "device_diag",
        "repo_audit",
        "cloud_triage",
        "incident_log",
        "network_guard"
      ]
    },
    "source_host": {
      "type": "string",
      "minLength": 1,
      "maxLength": 128
    },
    "entity": {
      "type": "string",
      "minLength": 1,
      "maxLength": 128
    },
    "summary": {
      "type": "string",
      "minLength": 1,
      "maxLength": 1024
    },
    "indicators": {
      "type": "array",
      "items": {
        "type": "object",
        "additionalProperties": false,
        "required": ["kind", "value", "action"],
        "properties": {
          "kind": {
            "type": "string",
            "enum": [
              "phone",
              "handle",
              "url",
              "domain",
              "ip",
              "sha256",
              "advisory_id"
            ]
          },
          "value": {
            "type": "string",
            "maxLength": 256
          },
          "action": {
            "type": "string",
            "maxLength": 128
          }
        }
      }
    },
    "staging_readonly": {
      "type": "boolean"
    }
  }
}
EOF

cat <<'EOF' > "$WS/telagard/ingest.py"
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SECRET_PATTERNS = [
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b"),
    re.compile(r"\bghp_[0-9A-Za-z]{36}\b"),
    re.compile(r"\bgithub_pat_[0-9A-Za-z_]{22,}\b"),
    re.compile(r"(?i)\b(bearer|token|password|secret|api[_-]?key)\s*[:=]\s*[^\s,;]+"),
]

ALLOWED_CHANNELS = {
    "sms_outreach",
    "device_diag",
    "repo_audit",
    "cloud_triage",
    "incident_log",
    "network_guard",
}

ALLOWED_INDICATOR_KINDS = {
    "phone",
    "handle",
    "url",
    "domain",
    "ip",
    "sha256",
    "advisory_id",
}

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def scrub_text(value: str) -> str:
    out = value
    for pat in SECRET_PATTERNS:
        out = pat.sub("[REDACTED:SECRET]", out)
    return out


def compute_record_id(core_payload: dict[str, Any]) -> str:
    canonical = json.dumps(core_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def is_staging_readonly(staging_dir: Path) -> bool:
    if not staging_dir.exists():
        return True
    for root, dirs, files in os.walk(staging_dir):
        for name in files + dirs:
            mode = (Path(root) / name).stat().st_mode
            if mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH):
                return False
    return not bool(staging_dir.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def validate_record(record: dict[str, Any]) -> None:
    expected_keys = {
        "record_id",
        "observed_at_utc",
        "observed_epoch_ms",
        "tz_offset_seconds",
        "channel",
        "source_host",
        "entity",
        "summary",
        "indicators",
        "staging_readonly",
    }
    if set(record.keys()) != expected_keys:
        raise ValueError(f"Record keys mismatch: {sorted(record.keys())}")
    if not HEX64_RE.match(str(record["record_id"])):
        raise ValueError("Invalid record_id SHA-256 format")
    if not isinstance(record["observed_epoch_ms"], int) or record["observed_epoch_ms"] < 0:
        raise ValueError("Invalid observed_epoch_ms")
    if not isinstance(record["tz_offset_seconds"], int) or not (-43200 <= record["tz_offset_seconds"] <= 50400):
        raise ValueError("Invalid tz_offset_seconds")
    if record["channel"] not in ALLOWED_CHANNELS:
        raise ValueError(f"Unsupported channel: {record['channel']}")
    for field in ("source_host", "entity", "summary"):
        val = record[field]
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"Missing required string field: {field}")
    if not isinstance(record["indicators"], list):
        raise ValueError("indicators must be a list")
    for item in record["indicators"]:
        if set(item.keys()) != {"kind", "value", "action"}:
            raise ValueError(f"Invalid indicator keys: {sorted(item.keys())}")
        if item["kind"] not in ALLOWED_INDICATOR_KINDS:
            raise ValueError(f"Unsupported indicator kind: {item['kind']}")
        for ikey in ("kind", "value", "action"):
            if not isinstance(item[ikey], str) or len(item[ikey]) > 256:
                raise ValueError(f"Invalid indicator value for {ikey}")
    if not isinstance(record["staging_readonly"], bool):
        raise ValueError("staging_readonly must be boolean")


def build_telagard_record(
    *,
    channel: str,
    source_host: str,
    entity: str,
    summary: str,
    indicators: list[dict[str, str]],
    staging_readonly: bool,
    tz_offset_seconds: int = -21600,
    observed_at: datetime | None = None,
) -> dict[str, Any]:
    dt = (observed_at or datetime.now(timezone.utc)).astimezone(timezone.utc)
    core = {
        "observed_at_utc": dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "observed_epoch_ms": int(dt.timestamp() * 1000),
        "tz_offset_seconds": int(tz_offset_seconds),
        "channel": scrub_text(channel),
        "source_host": scrub_text(source_host),
        "entity": scrub_text(entity),
        "summary": scrub_text(summary),
        "indicators": [
            {
                "kind": scrub_text(item["kind"]),
                "value": scrub_text(item["value"]),
                "action": scrub_text(item["action"]),
            }
            for item in indicators
        ],
        "staging_readonly": bool(staging_readonly),
    }
    record = {"record_id": compute_record_id(core), **core}
    validate_record(record)
    return record


def append_deduplicated(records: list[dict[str, Any]], store_path: Path) -> tuple[int, int]:
    store_path.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    if store_path.exists():
        for line in store_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            existing = json.loads(line)
            validate_record(existing)
            seen.add(existing["record_id"])

    added = 0
    skipped = 0
    with store_path.open("a", encoding="utf-8") as fh:
        for rec in records:
            validate_record(rec)
            rid = rec["record_id"]
            if rid in seen:
                skipped += 1
                continue
            seen.add(rid)
            fh.write(json.dumps(rec, sort_keys=True, separators=(",", ":")) + "\n")
            added += 1
    return added, skipped


if __name__ == "__main__":
    ws = Path("/home/re1Lucky365/master-hub")
    readonly_ok = is_staging_readonly(ws / "resurface_staging")
    initial_records = [
        build_telagard_record(
            channel="sms_outreach",
            source_host="SM-S711U",
            entity="WK Precision Enterprise LLC",
            summary="Unsolicited commercial lending outreach addressed to third party regarding towing.",
            indicators=[{"kind": "phone", "value": "(844) 908-4415", "action": "blocked_and_reported_spam"}],
            staging_readonly=readonly_ok,
            observed_at=datetime(2026, 12, 8, 21, 22, 0, tzinfo=timezone.utc),
        ),
        build_telagard_record(
            channel="device_diag",
            source_host="SM-S711U",
            entity="WK Precision Enterprise LLC",
            summary="Android 10 / Chrome 160 diagnostic snapshot normalized with reduced UA and CST offset.",
            indicators=[{"kind": "url", "value": "https://safety.google/intl/en_us/products/#android", "action": "verified_snapshot"}],
            staging_readonly=readonly_ok,
            observed_at=datetime(2026, 12, 8, 21, 26, 0, tzinfo=timezone.utc),
        ),
    ]
    added, skipped = append_deduplicated(initial_records, ws / "telagard" / "events.jsonl")
    print(
        f"Telagard ingest complete: added={added}, skipped_duplicates={skipped}, "
        f"staging_readonly={readonly_ok}, out={ws / 'telagard' / 'events.jsonl'}"
    )
EOF
set -euo pipefail
WS="/home/re1Lucky365/master-hub"
chmod -R a-w "$WS/resurface_staging" 2>/dev/null || true
test -z "$(git -C "$WS" status --porcelain -- resurface_staging)"
python3 "$WS/telagard/ingest.py"
make -C "$WS" test WORKSPACE="$WS"
set -euo pipefail
WS="/home/re1Lucky365/master-hub"
LEDGER_OUT="$WS/telagard/events.jsonl"

# First run populates initial records; second run verifies deduplication
python3 "$WS/telagard/ingest.py"
python3 "$WS/telagard/ingest.py"

# 1. Verify every non-empty line is valid JSON with a unique 64-char hex record_id
python3 - "$LEDGER_OUT" <<'PY'
import json
import re
import sys
from pathlib import Path

path = Path(sys.argv[1])
assert path.is_file(), f"Missing {path}"
lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
assert len(lines) >= 2, "Expected at least 2 records in events.jsonl"

seen_ids = set()
hex64 = re.compile(r"^[0-9a-f]{64}$")
for idx, line in enumerate(lines, start=1):
    obj = json.loads(line)
    rid = obj.get("record_id", "")
    assert hex64.match(rid), f"Line {idx} has invalid record_id: {rid}"
    assert rid not in seen_ids, f"Duplicate record_id found on line {idx}: {rid}"
    seen_ids.add(rid)

print(f"Verified {len(lines)} unique JSONL records in {path}.")
PY

# 2. Verify zero secret or private-key strings exist in telagard/events.jsonl
if grep -nE -- '(BEGIN (RSA|EC|OPENSSH|PGP|DSA) PRIVATE KEY|AKIA[0-9A-Z]{16}|xox[baprs]-[0-9A-Za-z-]{10,}|ghp_[0-9A-Za-z]{36}|github_pat_[0-9A-Za-z_]{22,})' "$LEDGER_OUT"; then
  echo "FAIL: secret or key marker found in $LEDGER_OUT"
  exit 1
fi
echo "PASS: zero secret markers found in $LEDGER_OUT"
set -euo pipefail
WS="/home/re1Lucky365/master-hub"
cd "$WS"

if [ -d "$WS/resurface_staging" ]; then
  chmod -R a-w "$WS/resurface_staging"
fi

make -C "$WS" test WORKSPACE="$WS"

if [ -d "$WS/resurface_staging" ]; then
  chmod -R a-w "$WS/resurface_staging"
  test -z "$(git -C "$WS" status --porcelain -- resurface_staging)"
  if find "$WS/resurface_staging" -type f -perm /222 | grep -q .; then
    echo "FAIL: writable file detected inside resurface_staging"
    exit 1
  fi
  echo "PASS: resurface_staging is read-only with zero working-tree changes."
fi

git -C "$WS" status --short
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SECRET_PATTERNS = [
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b"),
    re.compile(r"\bghp_[0-9A-Za-z]{36}\b"),
    re.compile(r"\bgithub_pat_[0-9A-Za-z_]{22,}\b"),
    re.compile(r"(?i)\b(bearer|token|password|secret|api[_-]?key)\s*[:=]\s*[^\s,;]+"),
]


def scrub(text: str) -> str:
    out = text
    for pat in SECRET_PATTERNS:
        out = pat.sub("[REDACTED:SECRET]", out)
    return out


def staging_is_readonly(staging_dir: Path) -> bool:
    if not staging_dir.exists():
        return True
    for root, dirs, files in os.walk(staging_dir):
        for entry in files + dirs:
            mode = (Path(root) / entry).stat().st_mode
            if mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH):
                return False
    return not bool(staging_dir.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def build_summary(events_path: Path, staging_dir: Path) -> dict[str, Any]:
    channel_counts: Counter[str] = Counter()
    indicator_counts: Counter[tuple[str, str]] = Counter()
    total_events = 0

    if events_path.exists():
        for line in events_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            total_events += 1
            channel = scrub(str(rec.get("channel", "unknown")))
            channel_counts[channel] += 1
            for ind in rec.get("indicators", []):
                kind = scrub(str(ind.get("kind", "unknown")))
                val = scrub(str(ind.get("value", "")))
                indicator_counts[(kind, val)] += 1

    top_indicators = [
        {"kind": kind, "value": val, "seen_count": count}
        for (kind, val), count in sorted(indicator_counts.items(), key=lambda item: (-item[1], item[0][0], item[0][1]))
    ]

    payload_core = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "entity": "WK Precision Enterprise LLC",
        "staging_readonly": staging_is_readonly(staging_dir),
        "total_events": total_events,
        "by_channel": dict(sorted(channel_counts.items())),
        "indicators": top_indicators,
    }
    digest = hashlib.sha256(
        json.dumps(payload_core, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {"summary_sha256": digest, **payload_core}


def run(workspace: Path = Path("/home/re1Lucky365/master-hub")) -> Path:
    events_path = workspace / "telagard" / "events.jsonl"
    staging_dir = workspace / "resurface_staging"
    out_file = workspace / "telagard" / "outbox" / "indicator_summary.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    summary = build_summary(events_path, staging_dir)
    out_file.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out_file


if __name__ == "__main__":
    written = run()
    print(f"Wrote {written}")
.PHONY: telagard-addons

telagard-addons: test
	@set -euo pipefail; \
	$(enforce_readonly_staging); \
	python3 "$(WORKSPACE)/telagard/ingest.py"; \
	python3 "$(WORKSPACE)/telagard/addons/indicator_classifier.py"; \
	$(scan_git_secrets); \
	$(enforce_readonly_staging)
README.md48e91aaa4894cd60f1f0779a5b6b54af27ba65b06ab2402c609079e191c58389726f09008b1c09ddYour local-first, privacy-focused security environment is anchored to verified corporate and cryptographic parameters: 
  * Legal Principal & Managing Principal: Robert Edward Evans (Born October 9, 1981). 
  * Registered Entity: WK Precision Enterprise LLC (Registered in the State of Indiana). 
  * Primary Signing & Recovery Email: evansrobert517@gmail.com. 
  * Active GitHub Handles: re1Lucky365 and adpsnake7-beep. 
  * Primary Workspace: /home/re1Lucky365/master-hub. 
 2. Comprehensive System Configuration & Automation Scripts 
 A. Systemd Service Unit: SIEM Integrity Monitor 
 Save as /etc/systemd/system/siem-integrity-monitor.service: 
 [Unit] 
 Description=Enterprise SIEM Integrity & GPG Signature Monitor (WK Precision Enterprise LLC) 
 After=network.target journald.service 
  
 [Service] 
 Type=simple 
 User=root 
 WorkingDirectory=/home/re1Lucky365/master-hub 
 ExecStart=/usr/bin/python3 /home/re1Lucky365/master-hub/scripts/siem_alert_monitor.py 
 Restart=always 
 RestartSec=10 
  
 [Install] 
 WantedBy=multi-user.target 
  
 B. Python SIEM Alert & GPG Auditor Daemon 
 Save as scripts/siem_alert_monitor.py: 
 #!/usr/bin/env python3 
 """ 
 SIEM Alert Monitor & Integrity Auditor 
 Continuously validates Git GPG commit signatures and immutable ledger integrity. 
 Emits structured JSON alerts to syslog. 
 """ 
  
 import subprocess 
 import syslog 
 import time 
 import json 
 import os 
 from datetime import datetime, timezone 
  
 CHECK_INTERVAL_SECONDS = 60 
 REPO_PATH = os.path.expanduser("~/master-hub") 
  
 def log_siem_alert(severity: str, event_type: str, message: str): 
     alert_payload = { 
         "timestamp_utc": datetime.now(timezone.utc).isoformat(), 
         "severity": severity, 
         "event_type": event_type, 
         "message": message, 
         "source_host": os.uname().nodename, 
         "registered_owner": "Robert Edward Evans (WK Precision Enterprise LLC)" 
     } 
      
     formatted_log = json.dumps(alert_payload) 
     if severity == "CRITICAL": 
         syslog.syslog(syslog.LOG_CRIT, f"SIEM_ALERT: {formatted_log}") 
     else: 
         syslog.syslog(syslog.LOG_WARNING, f"SIEM_ALERT: {formatted_log}") 
     print(f"[{severity}] {event_type}: {message}") 
  
 def verify_git_gpg_signature() -> bool: 
     try: 
         os.chdir(REPO_PATH) 
         result = subprocess.run( 
             ["git", "log", "-1", "--pretty=format:%G?"], 
             capture_output=True, 
             text=True, 
             check=True 
         ) 
         sig_status = result.stdout.strip() 
         if sig_status == 'G': 
             return True 
         elif sig_status in ['B', 'E']: 
             log_siem_alert("CRITICAL", "GPG_SIGNATURE_INVALID", f"Commit GPG signature verification failed with status: '{sig_status}'. Potential tampering detected.") 
             return False 
     except Exception as e: 
         log_siem_alert("WARNING", "GIT_AUDIT_ERROR", f"Could not audit git repository: {e}") 
     return True 
  
 if __name__ == "__main__": 
     syslog.openlog("siem-integrity-monitor", syslog.LOG_PID, syslog.LOG_DAEMON) 
     log_siem_alert("INFO", "MONITOR_STARTED", "SIEM Integrity & GPG Signature Monitor initialized.") 
     while True: 
         verify_git_gpg_signature() 
         time.sleep(CHECK_INTERVAL_SECONDS) 
  
 C. Cryptographic Asset & Copyright Anchoring Utility 
 Save as scripts/ownership_assertion.py: 
 #!/usr/bin/env python3 
 """ 
 WK Precision Enterprise LLC - Cryptographic Asset & Copyright Anchoring Utility 
 Generates tamper-proof SHA-512 asset fingerprints and GPG-signed ownership declarations. 
 """ 
  
 import os 
 import sys 
 import hashlib 
 import json 
 import subprocess 
 from datetime import datetime, timezone 
  
 OWNER_NAME = "Robert Edward Evans" 
 ENTITY = "WK Precision Enterprise LLC" 
 SIGNING_EMAIL = "evansrobert517@gmail.com" 
  
 def generate_asset_manifest(target_file_or_dir: str): 
     print(f"[*] Generating cryptographic ownership manifest for: {target_file_or_dir}") 
     timestamp = datetime.now(timezone.utc).isoformat() 
      
     hasher = hashlib.sha512() 
     if os.path.isfile(target_file_or_dir): 
         with open(target_file_or_dir, "rb") as f: 
             while chunk := f.read(8192): 
                 hasher.update(chunk) 
     elif os.path.isdir(target_file_or_dir): 
         for root, _, files in os.walk(target_file_or_dir): 
             if ".git" in root or "recovery_bundle" in root: 
                 continue 
             for file in sorted(files): 
                 filepath = os.path.join(root, file) 
                 try: 
                     with open(filepath, "rb") as f: 
                         while chunk := f.read(8192): 
                             hasher.update(chunk) 
                 except Exception: 
                     pass 
  
     asset_hash = hasher.hexdigest() 
      
     manifest = { 
         "owner": OWNER_NAME, 
         "legal_entity": ENTITY, 
         "email": SIGNING_EMAIL, 
         "target": target_file_or_dir, 
         "timestamp_utc": timestamp, 
         "sha512_fingerprint": asset_hash, 
         "rights": "All rights reserved. Unauthorized reproduction or identity misappropriation is strictly prohibited." 
     } 
      
     manifest_filename = f"ownership_manifest_{int(datetime.now().timestamp())}.json" 
     with open(manifest_filename, "w", encoding="utf-8") as out: 
         out.write(json.dumps(manifest, indent=2)) 
          
     print(f"[+] Manifest created successfully: {manifest_filename}") 
     print(f"    Asset SHA-512: {asset_hash}") 
      
     try: 
         subprocess.run(["gpg", "--detach-sign", "--armor", manifest_filename], check=True) 
         print(f"[+] GPG detached signature generated: {manifest_filename}.asc") 
     except Exception as e: 
         print(f"[-] Notice: GPG signature skipped or failed ({e}).") 
  
 if __name__ == "__main__": 
     target = sys.argv[1] if len(sys.argv) > 1 else "." 
     generate_asset_manifest(target) 
  
 D. GitHub Actions GPG Enforcement Workflow 
 Save as .github/workflows/gpg-signature-enforcement.yml: 
 name: Enforce GPG Commit Signature & Principal Provenance 
  
 on: 
   pull_request: 
     branches: [ "main", "master" ] 
     types: [ opened, synchronize, reopened ] 
   push: 
     branches: [ "main", "master" ] 
  
 permissions: 
   contents: read 
   pull-requests: read 
  
 jobs: 
   verify-gpg-and-author: 
     name: Cryptographic GPG & Principal Audit 
     runs-on: ubuntu-latest 
     steps: 
       - name: Checkout Full Commit History 
         uses: actions/checkout@v4 
         with: 
           fetch-depth: 0 
  
       - name: Import Authorized Public GPG Key 
         env: 
           GPG_PUBLIC_KEY: ${{ secrets.AUTHORIZED_GPG_PUBLIC_KEY }} 
         run: | 
           if [ -z "$GPG_PUBLIC_KEY" ]; then 
             echo "::error::AUTHORIZED_GPG_PUBLIC_KEY secret is missing." 
             exit 1 
           fi 
           echo "$GPG_PUBLIC_KEY" | gpg --batch --import 
  
       - name: Audit Commit Signatures and Author Identity 
         run: | 
           RANGE="${{ github.event.pull_request.base.sha }}..${{ github.event.pull_request.head.sha }}" 
           if [ "${{ github.event_name }}" = "push" ]; then 
             RANGE="${{ github.event.before }}..${{ github.sha }}" 
           fi 
  
           COMMITS=$(git rev-list "$RANGE" 2>/dev/null || git rev-list -n 5 HEAD) 
           FAILED=0 
  
           for COMMIT in $COMMITS; do 
             SIG_STATUS=$(git log -1 --pretty=format:"%G?" "$COMMIT") 
             AUTHOR_EMAIL=$(git log -1 --pretty=format:"%ae" "$COMMIT") 
             SUBJECT=$(git log -1 --pretty=format:"%s" "$COMMIT") 
  
             if [ "$AUTHOR_EMAIL" != "evansrobert517@gmail.com" ]; then 
               echo "::error::Unauthorized author email '$AUTHOR_EMAIL' on commit $COMMIT ($SUBJECT)." 
               FAILED=1 
             fi 
  
             if [ "$SIG_STATUS" != "G" ]; then 
               echo "::error::Commit $COMMIT ($SUBJECT) failed GPG signature check (Status: '$SIG_STATUS')." 
               FAILED=1 
             else 
               echo "[VERIFIED] $COMMIT ($SUBJECT) signed by $AUTHOR_EMAIL" 
             fi 
           done 
  
           if [ "$FAILED" -ne 0 ]; then 
             exit 1 
           fi 
  
 3. Operational Control & Verification Commands 
 Execute the following commands in your terminal to initialize and monitor your local infrastructure: 
 # 1. Configure global Git identity and strict GPG signing 
 git config --global user.name "Robert Edward Evans" 
 git config --global user.email "evansrobert517@gmail.com" 
 git config --global commit.gpgsign true 
  
 # 2. Reload systemd and start the SIEM monitor daemon 
 sudo systemctl daemon-reload 
 sudo systemctl enable siem-integrity-monitor.service 
 sudo systemctl start siem-integrity-monitor.service 
  
 # 3. Check live service status and tail real-time security logs 
 sudo systemctl status siem-integrity-monitor.service 
 journalctl -t siem-integrity-monitor -f 
  
 October journald.servicegithub.event.pull_request.base.shagithub.event.pull_request.head.shatar -I zstd -cf - ~/private_verification_docs | gpg --symmetric --cipher-algo AES256 -o ~/vault_verification.tar.zst.gpg 
 Another one of my old accounts I want to write up another legal rights ownership legal licenses  using my driver's license and social security card and date of birth and address and phone number and debit card and banking credentials and everything else needed to provide proof of ownership and reclaim everything that is rightfully mine legally without breaking any laws written with my GitHub respiratory systems global monitoring everything[Unit] 
 Description=Enterprise SIEM Integrity & GPG Signature Monitor (WK Precision Enterprise LLC) 
 After=network.target journald.service 
  
 [Service] 
 Type=simple 
 User=root 
 WorkingDirectory=/home/re1Lucky365/master-hub 
 ExecStart=/usr/bin/python3 /home/re1Lucky365/master-hub/scripts/siem_alert_monitor.py 
 Restart=always 
 RestartSec=10 
  
 [Install] 
 WantedBy=multi-user.target 
 #!/usr/bin/env python3 
 """ 
 SIEM Alert Monitor & Integrity Auditor 
 Continuously validates Git GPG commit signatures and immutable ledger integrity. 
 Emits structured JSON alerts to syslog. 
 """ 
  
 import subprocess 
 import syslog 
 import time 
 import json 
 import os 
 from datetime import datetime, timezone 
  
 CHECK_INTERVAL_SECONDS = 60 
 REPO_PATH = os.path.expanduser("~/master-hub") 
  
 def log_siem_alert(severity: str, event_type: str, message: str): 
     alert_payload = { 
         "timestamp_utc": datetime.now(timezone.utc).isoformat(), 
         "severity": severity, 
         "event_type": event_type, 
         "message": message, 
         "source_host": os.uname().nodename, 
         "registered_owner": "Robert Edward Evans (WK Precision Enterprise LLC)" 
     } 
      
     formatted_log = json.dumps(alert_payload) 
     if severity == "CRITICAL": 
         syslog.syslog(syslog.LOG_CRIT, f"SIEM_ALERT: {formatted_log}") 
     else: 
         syslog.syslog(syslog.LOG_WARNING, f"SIEM_ALERT: {formatted_log}") 
     print(f"[{severity}] {event_type}: {message}") 
  
 def verify_git_gpg_signature() -> bool: 
     try: 
         os.chdir(REPO_PATH) 
         result = subprocess.run( 
             ["git", "log", "-1", "--pretty=format:%G?"], 
             capture_output=True, 
             text=True, 
             check=True 
         ) 
         sig_status = result.stdout.strip() 
         if sig_status == 'G': 
             return True 
         elif sig_status in ['B', 'E']: 
             log_siem_alert("CRITICAL", "GPG_SIGNATURE_INVALID", f"Commit GPG signature verification failed with status: '{sig_status}'. Potential tampering detected.") 
             return False 
     except Exception as e: 
         log_siem_alert("WARNING", "GIT_AUDIT_ERROR", f"Could not audit git repository: {e}") 
     return True 
  
 if __name__ == "__main__": 
     syslog.openlog("siem-integrity-monitor", syslog.LOG_PID, syslog.LOG_DAEMON) 
     log_siem_alert("INFO", "MONITOR_STARTED", "SIEM Integrity & GPG Signature Monitor initialized.") 
     while True: 
         verify_git_gpg_signature() 
         time.sleep(CHECK_INTERVAL_SECONDS) 
 #!/usr/bin/env python3 
 """ 
 WK Precision Enterprise LLC - Cryptographic Asset & Copyright Anchoring Utility 
 Generates tamper-proof SHA-512 asset fingerprints and GPG-signed ownership declarations. 
 """ 
  
 import os 
 import sys 
 import hashlib 
 import json 
 import subprocess 
 from datetime import datetime, timezone 
  
 OWNER_NAME = "Robert Edward Evans" 
 ENTITY = "WK Precision Enterprise LLC" 
 SIGNING_EMAIL = "evansrobert517@gmail.com" 
  
 def generate_asset_manifest(target_file_or_dir: str): 
     print(f"[*] Generating cryptographic ownership manifest for: {target_file_or_dir}") 
     timestamp = datetime.now(timezone.utc).isoformat() 
      
     hasher = hashlib.sha512() 
     if os.path.isfile(target_file_or_dir): 
         with open(target_file_or_dir, "rb") as f: 
             while chunk := f.read(8192): 
                 hasher.update(chunk) 
     elif os.path.isdir(target_file_or_dir): 
         for root, _, files in os.walk(target_file_or_dir): 
             if ".git" in root or "recovery_bundle" in root: 
                 continue 
             for file in sorted(files): 
                 filepath = os.path.join(root, file) 
                 try: 
                     with open(filepath, "rb") as f: 
                         while chunk := f.read(8192): 
                             hasher.update(chunk) 
                 except Exception: 
                     pass 
  
     asset_hash = hasher.hexdigest() 
      
     manifest = { 
         "owner": OWNER_NAME, 
         "legal_entity": ENTITY, 
         "email": SIGNING_EMAIL, 
         "target": target_file_or_dir, 
         "timestamp_utc": timestamp, 
         "sha512_fingerprint": asset_hash, 
         "rights": "All rights reserved. Unauthorized reproduction or identity misappropriation is strictly prohibited." 
     } 
      
     manifest_filename = f"ownership_manifest_{int(datetime.now().timestamp())}.json" 
     with open(manifest_filename, "w", encoding="utf-8") as out: 
         out.write(json.dumps(manifest, indent=2)) 
          
     print(f"[+] Manifest created successfully: {manifest_filename}") 
     print(f"    Asset SHA-512: {asset_hash}") 
      
     try: 
         subprocess.run(["gpg", "--detach-sign", "--armor", manifest_filename], check=True) 
         print(f"[+] GPG detached signature generated: {manifest_filename}.asc") 
     except Exception as e: 
         print(f"[-] Notice: GPG signature skipped or failed ({e}).") 
  
 if __name__ == "__main__": 
     target = sys.argv[1] if len(sys.argv) > 1 else "." 
     generate_asset_manifest(target) 
 name: Enforce GPG Commit Signature & Principal Provenance 
  
 on: 
   pull_request: 
     branches: [ "main", "master" ] 
     types: [ opened, synchronize, reopened ] 
   push: 
     branches: [ "main", "master" ] 
  
 permissions: 
   contents: read 
   pull-requests: read 
  
 jobs: 
   verify-gpg-and-author: 
     name: Cryptographic GPG & Principal Audit 
     runs-on: ubuntu-latest 
     steps: 
       - name: Checkout Full Commit History 
         uses: actions/checkout@v4 
         with: 
           fetch-depth: 0 
  
       - name: Import Authorized Public GPG Key 
         env: 
           GPG_PUBLIC_KEY: ${{ secrets.AUTHORIZED_GPG_PUBLIC_KEY }} 
         run: | 
           if [ -z "$GPG_PUBLIC_KEY" ]; then 
             echo "::error::AUTHORIZED_GPG_PUBLIC_KEY secret is missing." 
             exit 1 
           fi 
           echo "$GPG_PUBLIC_KEY" | gpg --batch --import 
  
       - name: Audit Commit Signatures and Author Identity 
         run: | 
           RANGE="${{ github.event.pull_request.base.sha }}..${{ github.event.pull_request.head.sha }}" 
           if [ "${{ github.event_name }}" = "push" ]; then 
             RANGE="${{ github.event.before }}..${{ github.sha }}" 
           fi 
  
           COMMITS=$(git rev-list "$RANGE" 2>/dev/null || git rev-list -n 5 HEAD) 
           FAILED=0 
  
           for COMMIT in $COMMITS; do 
             SIG_STATUS=$(git log -1 --pretty=format:"%G?" "$COMMIT") 
             AUTHOR_EMAIL=$(git log -1 --pretty=format:"%ae" "$COMMIT") 
             SUBJECT=$(git log -1 --pretty=format:"%s" "$COMMIT") 
  
             if [ "$AUTHOR_EMAIL" != "evansrobert517@gmail.com" ]; then 
               echo "::error::Unauthorized author email '$AUTHOR_EMAIL' on commit $COMMIT ($SUBJECT)." 
               FAILED=1 
             fi 
  
             if [ "$SIG_STATUS" != "G" ]; then 
               echo "::error::Commit $COMMIT ($SUBJECT) failed GPG signature check (Status: '$SIG_STATUS')." 
               FAILED=1 
             else 
               echo "[VERIFIED] $COMMIT ($SUBJECT) signed by $AUTHOR_EMAIL" 
             fi 
           done 
  
           if [ "$FAILED" -ne 0 ]; then 
             exit 1 
           fi 
 # 1. Configure global Git identity and strict GPG signing 
 git config --global user.name "Robert Edward Evans" 
 git config --global user.email "evansrobert517@gmail.com" 
 git config --global commit.gpgsign true 
  
 # 2. Reload systemd and start the SIEM monitor daemon 
 sudo systemctl daemon-reload 
 sudo systemctl enable siem-integrity-monitor.service 
 sudo systemctl start siem-integrity-monitor.service 
  
 # 3. Check live service status and tail real-time security logs 
 sudo systemctl status siem-integrity-monitor.service 
 journalctl -t siem-integrity-monitor -f 
 Here is the fully expanded, enterprise-grade architecture and operational execution package for WK Precision Enterprise LLC and Robert Edward Evans (re1Lucky365, adpsnake7-beep), consolidating your zero-trust infrastructure, GPG signature enforcement, SIEM monitoring, and legal recovery frameworks. 
 1. Enterprise Architecture & Identity Matrix 
 Your local-first, privacy-focused security environment is anchored to verified corporate and cryptographic parameters: 
  * Legal Principal & Managing Principal: Robert Edward Evans (Born October 9, 1981). 
  * Registered Entity: WK Precision Enterprise LLC (Registered in the State of Indiana). 
  * Primary Signing & Recovery Email: evansrobert517@gmail.com. 
  * Active GitHub Handles: re1Lucky365 and adpsnake7-beep. 
  * Primary Workspace: /home/re1Lucky365/master-hub. 
 2. Comprehensive System Configuration & Automation Scripts 
 A. Systemd Service Unit: SIEM Integrity Monitor 
 Save as /etc/systemd/system/siem-integrity-monitor.service: 
 [Unit] 
 Description=Enterprise SIEM Integrity & GPG Signature Monitor (WK Precision Enterprise LLC) 
 After=network.target journald.service 
  
 [Service] 
 Type=simple 
 User=root 
 WorkingDirectory=/home/re1Lucky365/master-hub 
 ExecStart=/usr/bin/python3 /home/re1Lucky365/master-hub/scripts/siem_alert_monitor.py 
 Restart=always 
 RestartSec=10 
  
 [Install] 
 WantedBy=multi-user.target 
  
 B. Python SIEM Alert & GPG Auditor Daemon 
 Save as scripts/siem_alert_monitor.py: 
 #!/usr/bin/env python3 
 """ 
 SIEM Alert Monitor & Integrity Auditor 
 Continuously validates Git GPG commit signatures and immutable ledger integrity. 
 Emits structured JSON alerts to syslog. 
 """ 
  
 import subprocess 
 import syslog 
 import time 
 import json 
 import os 
 from datetime import datetime, timezone 
  
 CHECK_INTERVAL_SECONDS = 60 
 REPO_PATH = os.path.expanduser("~/master-hub") 
  
 def log_siem_alert(severity: str, event_type: str, message: str): 
     alert_payload = { 
         "timestamp_utc": datetime.now(timezone.utc).isoformat(), 
         "severity": severity, 
         "event_type": event_type, 
         "message": message, 
         "source_host": os.uname().nodename, 
         "registered_owner": "Robert Edward Evans (WK Precision Enterprise LLC)" 
     } 
      
     formatted_log = #!/usr/bin/env bash
set -euo pipefail

STAMP_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
EPOCH_MS="$(( $(date -u +%s) * 1000 ))"
TARGET_ROOT="${1:-$HOME}"
OUT_DIR="${2:-./audit_reports/earliest_raw_${EPOCH_MS}}"

mkdir -p "$OUT_DIR"

{
  echo "timestamp_utc=${STAMP_UTC}"
  echo "epoch_ms=${EPOCH_MS}"
  echo "target_root=${TARGET_ROOT}"
} > "${OUT_DIR}/meta.txt"

# 1. Oldest-first candidate files across target root (read-only metadata listing)
find "$TARGET_ROOT" \
  \( -path '*/proc' -o -path '*/sys' -o -path '*/dev' -o -path "$OUT_DIR" \) -prune -o \
  -type f -printf '%T@ %TY-%Tm-%TdT%TH:%TM:%TSZ %s %p\n' 2>/dev/null \
  | sort -n \
  | head -n 200 > "${OUT_DIR}/oldest_files_top200.txt" || true

# 2. Locate git bundles, restic repos, and staging folders
find "$TARGET_ROOT" \
  \( -path '*/proc' -o -path '*/sys' -o -path '*/dev' -o -path "$OUT_DIR" \) -prune -o \
  \( -iname '*.bundle' -o -iname '*restic*' -o -iname '*staging*' -o -iname '*resurface*' \) \
  -ls 2>/dev/null > "${OUT_DIR}/archives_and_staging.txt" || true

# 3. List ZFS snapshots if ZFS is available
if command -v zfs >/dev/null 2>&1; then
  zfs list -t snapshot -o name,creation,used,refer 2>/dev/null > "${OUT_DIR}/zfs_snapshots.txt" || true
fi

echo "Read-only raw/archive discovery saved to ${OUT_DIR}"
I want to find everything that is rightfully mine legally and safely and secure and clean and honest and fair and lawful
I want to build something that can Search the dark web for my identity information and apps and devices and accounts and passwords reverse shell and raspberry pi
Search the dark web for my identity information and apps and devices and accounts and passwords reverse shell and raspberry piI want to find everything that is rightfully mine legally and safely and secure and clean and honest and fair and lawfulindex.htmlmain.jsstyle.cssfeatured-horse.jpgprivacy-policy.htmlterms-of-service.htmlart-licensing.html<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <meta http-equiv="Content-Security-Policy" content="upgrade-insecure-requests" />
  <title>Brandy Lynn Snyder | Digital Art & Creative Studio</title>
  <style>
    :root {
      --bg-primary: #0B132B;
      --bg-card: #1C2541;
      --accent-gold: #D4AF37;
      --accent-cyan: #38BDF8;
      --text-light: #F8FAFC;
      --text-muted: #94A3B8;
    }
    body {
      margin: 0;
      font-family: 'Inter', system-ui, sans-serif;
      background-color: var(--bg-primary);
      color: var(--text-light);
      line-height: 1.6;
    }
    header {
      padding: 2rem 5%;
      border-bottom: 1px solid rgba(212, 175, 55, 0.3);
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    .brand-title {
      font-size: 1.5rem;
      letter-spacing: 0.08em;
      color: var(--accent-gold);
      font-weight: 700;
      text-transform: uppercase;
    }
    nav a {
      color: var(--text-light);
      text-decoration: none;
      margin-left: 1.5rem;
      font-size: 0.95rem;
    }
    nav a:hover { color: var(--accent-cyan); }
    .hero {
      text-align: center;
      padding: 4rem 5% 2rem;
      max-width: 800px;
      margin: 0 auto;
    }
    .gallery-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
      gap: 2rem;
      padding: 2rem 5% 4rem;
      max-width: 1200px;
      margin: 0 auto;
    }
    .art-card {
      background: var(--bg-card);
      border: 1px solid rgba(212, 175, 55, 0.35);
      border-radius: 12px;
      overflow: hidden;
      padding: 1rem;
    }
    .art-card img {
      width: 100%;
      border-radius: 8px;
      display: block;
    }
    .btn-gold {
      display: inline-block;
      margin-top: 1rem;
      padding: 0.65rem 1.25rem;
      background: var(--accent-gold);
      color: #0B132B;
      font-weight: 600;
      text-decoration: none;
      border-radius: 6px;
    }
    footer {
      border-top: 1px solid rgba(148, 163, 184, 0.2);
      padding: 2rem 5%;
      text-align: center;
      color: var(--text-muted);
      font-size: 0.85rem;
    }
    footer a { color: var(--accent-cyan); margin: 0 0.75rem; }
  </style>
</head>
<body>
  <header>
    <div class="brand-title">Brandy Lynn Snyder</div>
    <nav>
      <a href="#gallery">Gallery</a>
      <a href="#licensing">Licensing</a>
      <a href="#privacy">Privacy &amp; Rights</a>
    </nav>
  </header>

  <section class="hero">
    <h1>Celestial Digital Art &amp; Original Creations</h1>
    <p>Explore limited-edition digital artworks, licensed prints, and custom visual assets crafted with precision and protected under transparent creator licensing.</p>
  </section>

  <main id="gallery" class="gallery-grid">
    <article class="art-card">
      <img src="assets/images/featured-horse.jpg" alt="Celestial Filigree Steed Digital Artwork" />
      <h3>Celestial Filigree Steed</h3>
      <p style="color: var(--text-muted); font-size: 0.9rem;">High-Resolution Digital Master • Personal &amp; Commercial Licenses Available</p>
      <a href="#licensing" class="btn-gold">View License Options</a>
    </article>
  </main>

  <footer id="privacy">
    <p>&copy; 2026 Brandy Lynn Snyder. All Rights Reserved.</p>
    <p>
      <a href="legal/privacy-policy.html">Privacy Policy</a> |
      <a href="legal/privacy-policy.html#do-not-sell">Do Not Sell or Share My Personal Information</a> |
      <a href="legal/terms-of-service.html">Terms &amp; Buyer Rights</a> |
      <a href="legal/art-licensing.html">AI &amp; Digital Art License</a>
    </p>
  </footer>
</body>
</html>
brandy-lynn-snyder-studio/
├── index.html                  # Main gallery & storefront landing page
├── assets/
│   ├── css/
│   │   └── style.css           # Brand color variables & responsive gallery grid
│   ├── js/
│   │   └── main.js             # Lightbox preview & license selector
│   └── images/
│       └── featured-horse.jpg  # Web-optimized gallery artwork
├── legal/
│   ├── privacy-policy.html     # CCPA/GDPR & "Do Not Sell My Info" compliance
│   ├── terms-of-service.html   # Platform rules, moderation, & buyer terms
│   └── art-licensing.html      # Personal vs. Commercial AI/Digital art license
├── .gitignore                  # Excludes local secrets, raw PSD/master files, .env
├── LICENSE                     # Code license (e.g., MIT for site template)
└── README.md                   # Documentation & deployment instructions
#!/usr/bin/env bash
set -euo pipefail

# Default GitHub owner/org; override via GH_OWNER env var or first argument
OWNER="${GH_OWNER:-${1:-re1Lucky365}}"
LOCAL_ROOT="${LOCAL_ROOT:-$PWD}"
BRANCH="${TARGET_BRANCH:-main}"
AUDIT_LIMIT="${AUDIT_LIMIT:-50}"

REPOS=(
  "adpBetty"
  "Master-Hub"
  "sovereign-global-law-hub"
  "master-legal-compendium"
  "Csv-to-openmetrics"
  "ghidra-mcp-repo-all-"
  "zapzap"
)

require_cmd() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "Error: required command '$1' not found in PATH." >&2
    exit 1
  }
}

require_cmd gh
require_cmd jq
require_cmd git

gh auth status >/dev/null 2>&1 || {
  echo "Error: GitHub CLI is not authenticated. Run 'gh auth login' first." >&2
  exit 1
}

apply_branch_protection() {
  local full_repo="$1"
  local branch="$2"

  echo "--- Applying branch protection: ${full_repo} (${branch}) ---"

  # Verify target branch exists; fall back to repo default branch if needed
  local target_branch="$branch"
  if ! gh api "repos/${full_repo}/branches/${target_branch}" >/dev/null 2>&1; then
    target_branch="$(gh api "repos/${full_repo}" --jq '.default_branch // empty')"
    if [[ -z "$target_branch" ]]; then
      echo "  [SKIP] Unable to determine default branch (repo may be empty or inaccessible)."
      return 0
    fi
    echo "  [INFO] Branch '${branch}' not found; using default branch '${target_branch}'."
  fi

  # PUT /repos/{owner}/{repo}/branches/{branch}/protection
  # Note: Signed commits are enforced via the dedicated required_signatures endpoint below.
  gh api --method PUT "repos/${full_repo}/branches/${target_branch}/protection" \
    --input - <<EOF >/dev/null
{
  "required_status_checks": null,
  "enforce_admins": true,
  "required_pull_request_reviews": {
    "dismiss_stale_reviews": true,
    "require_code_owner_reviews": false,
    "required_approving_review_count": 1
  },
  "restrictions": null,
  "required_linear_history": true,
  "allow_force_pushes": false,
  "allow_deletions": false,
  "block_creations": false,
  "required_conversation_resolution": true
}
EOF

  # Enforce required commit signatures on the protected branch
  gh api --method POST "repos/${full_repo}/branches/${target_branch}/protection/required_signatures" >/dev/null
  echo "  [OK] Branch protection and required signed commits enabled on '${target_branch}'."
}

audit_remote_signatures() {
  local full_repo="$1"
  local limit="$2"

  echo "--- Auditing GitHub commit verification: ${full_repo} (last ${limit} commits) ---"

  local commits_json
  if ! commits_json="$(gh api "repos/${full_repo}/commits?per_page=${limit}" 2>/dev/null)"; then
    echo "  [WARN] Could not fetch commits for ${full_repo}."
    return 0
  fi

  local total unsigned_count
  total="$(echo "$commits_json" | jq 'length')"
  unsigned_count="$(echo "$commits_json" | jq '[.[] | select(.commit.verification.verified != true)] | length')"

  echo "  Remote commits checked: ${total} | Unverified/Unsigned: ${unsigned_count}"

  if [[ "$unsigned_count" -gt 0 ]]; then
    echo "$commits_json" | jq -r '
      .[]
      | select(.commit.verification.verified != true)
      | "    [UNVERIFIED] \(.sha[0:8]) | \(.commit.author.date) | \(.commit.author.name) <\(.commit.author.email)> | reason=\(.commit.verification.reason) | \(.commit.message | split("\n")[0])"
    '
  fi
}

audit_local_gpg() {
  local repo_name="$1"
  local repo_path="${LOCAL_ROOT}/${repo_name}"

  if [[ ! -d "${repo_path}/.git" ]]; then
    echo "  [SKIP] Local git clone not found at ${repo_path}"
    return 0
  fi

  echo "--- Auditing local Git signatures: ${repo_path} ---"

  # Check local signing configuration
  local sign_flag gpg_format signing_key
  sign_flag="$(git -C "$repo_path" config --get commit.gpgsign || echo "unset")"
  gpg_format="$(git -C "$repo_path" config --get gpg.format || echo "openpgp")"
  signing_key="$(git -C "$repo_path" config --get user.signingkey || echo "unset")"
  echo "  Config: commit.gpgsign=${sign_flag} | gpg.format=${gpg_format} | user.signingkey=${signing_key}"

  # Inspect recent local commits using %G? (G=good, B=bad, U=good untrusted, X=expired, Y=expired key, R=revoked, E=error, N=no signature)
  local bad_or_unsigned=0
  while IFS='|' read -r oid sig_status author_info subject; do
    if [[ "$sig_status" != "G" ]]; then
      bad_or_unsigned=$((bad_or_unsigned + 1))
      echo "    [SIG=${sig_status}] ${oid:0:8} | ${author_info} | ${subject}"
    fi
  done < <(git -C "$repo_path" log -n "$AUDIT_LIMIT" --format='%H|%G?|%an <%ae>|%s')

  echo "  Local commits audited: up to ${AUDIT_LIMIT} | Non-'G' (good) signatures: ${bad_or_unsigned}"
}

for repo in "${REPOS[@]}"; do
  full_repo="${OWNER}/${repo}"
  echo "============================================================"
  echo "Target: ${full_repo}"
  echo "============================================================"

  if ! gh repo view "$full_repo" >/dev/null 2>&1; then
    echo "  [ERROR] Repository ${full_repo} not found or not accessible with current gh token."
    audit_local_gpg "$repo"
    continue
  fi

  apply_branch_protection "$full_repo" "$BRANCH"
  audit_remote_signatures "$full_repo" "$AUDIT_LIMIT"
  audit_local_gpg "$repo"
done

echo "============================================================"
echo "Completed branch protection enforcement and signature audit."
1
#!/usr/bin/env bash
set -euo pipefail

# Default GitHub owner/org; override via GH_OWNER env var or first argument
OWNER="${GH_OWNER:-${1:-re1Lucky365}}"
LOCAL_ROOT="${LOCAL_ROOT:-$PWD}"
BRANCH="${TARGET_BRANCH:-main}"
AUDIT_LIMIT="${AUDIT_LIMIT:-50}"

REPOS=(
  "adpBetty"
  "Master-Hub"
  "sovereign-global-law-hub"
  "master-legal-compendium"
  "Csv-to-openmetrics"
  "ghidra-mcp-repo-all-"
  "zapzap"
)

require_cmd() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "Error: required command '$1' not found in PATH." >&2
    exit 1
  }
}

require_cmd gh
require_cmd jq
require_cmd git

gh auth status >/dev/null 2>&1 || {
  echo "Error: GitHub CLI is not authenticated. Run 'gh auth login' first." >&2
  exit 1
}

apply_branch_protection() {
  local full_repo="$1"
  local branch="$2"

  echo "--- Applying branch protection: ${full_repo} (${branch}) ---"

  # Verify target branch exists; fall back to repo default branch if needed
  local target_branch="$branch"
  if ! gh api "repos/${full_repo}/branches/${target_branch}" >/dev/null 2>&1; then
    target_branch="$(gh api "repos/${full_repo}" --jq '.default_branch // empty')"
    if [[ -z "$target_branch" ]]; then
      echo "  [SKIP] Unable to determine default branch (repo may be empty or inaccessible)."
      return 0
    fi
    echo "  [INFO] Branch '${branch}' not found; using default branch '${target_branch}'."
  fi

  # PUT /repos/{owner}/{repo}/branches/{branch}/protection
  # Note: Signed commits are enforced via the dedicated required_signatures endpoint below.
  gh api --method PUT "repos/${full_repo}/branches/${target_branch}/protection" \
    --input - <<EOF >/dev/null
{
  "required_status_checks": null,
  "enforce_admins": true,
  "required_pull_request_reviews": {
    "dismiss_stale_reviews": true,
    "require_code_owner_reviews": false,
    "required_approving_review_count": 1
  },
  "restrictions": null,
  "required_linear_history": true,
  "allow_force_pushes": false,
  "allow_deletions": false,
  "block_creations": false,
  "required_conversation_resolution": true
}
EOF

  # Enforce required commit signatures on the protected branch
  gh api --method POST "repos/${full_repo}/branches/${target_branch}/protection/required_signatures" >/dev/null
  echo "  [OK] Branch protection and required signed commits enabled on '${target_branch}'."
}

audit_remote_signatures() {
  local full_repo="$1"
  local limit="$2"

  echo "--- Auditing GitHub commit verification: ${full_repo} (last ${limit} commits) ---"

  local commits_json
  if ! commits_json="$(gh api "repos/${full_repo}/commits?per_page=${limit}" 2>/dev/null)"; then
    echo "  [WARN] Could not fetch commits for ${full_repo}."
    return 0
  fi

  local total unsigned_count
  total="$(echo "$commits_json" | jq 'length')"
  unsigned_count="$(echo "$commits_json" | jq '[.[] | select(.commit.verification.verified != true)] | length')"

  echo "  Remote commits checked: ${total} | Unverified/Unsigned: ${unsigned_count}"

  if [[ "$unsigned_count" -gt 0 ]]; then
    echo "$commits_json" | jq -r '
      .[]
      | select(.commit.verification.verified != true)
      | "    [UNVERIFIED] \(.sha[0:8]) | \(.commit.author.date) | \(.commit.author.name) <\(.commit.author.email)> | reason=\(.commit.verification.reason) | \(.commit.message | split("\n")[0])"
    '
  fi
}

audit_local_gpg() {
  local repo_name="$1"
  local repo_path="${LOCAL_ROOT}/${repo_name}"

  if [[ ! -d "${repo_path}/.git" ]]; then
    echo "  [SKIP] Local git clone not found at ${repo_path}"
    return 0
  fi

  echo "--- Auditing local Git signatures: ${repo_path} ---"

  # Check local signing configuration
  local sign_flag gpg_format signing_key
  sign_flag="$(git -C "$repo_path" config --get commit.gpgsign || echo "unset")"
  gpg_format="$(git -C "$repo_path" config --get gpg.format || echo "openpgp")"
  signing_key="$(git -C "$repo_path" config --get user.signingkey || echo "unset")"
  echo "  Config: commit.gpgsign=${sign_flag} | gpg.format=${gpg_format} | user.signingkey=${signing_key}"

  # Inspect recent local commits using %G? (G=good, B=bad, U=good untrusted, X=expired, Y=expired key, R=revoked, E=error, N=no signature)
  local bad_or_unsigned=0
  while IFS='|' read -r oid sig_status author_info subject; do
    if [[ "$sig_status" != "G" ]]; then
      bad_or_unsigned=$((bad_or_unsigned + 1))
      echo "    [SIG=${sig_status}] ${oid:0:8} | ${author_info} | ${subject}"
    fi
  done < <(git -C "$repo_path" log -n "$AUDIT_LIMIT" --format='%H|%G?|%an <%ae>|%s')

  echo "  Local commits audited: up to ${AUDIT_LIMIT} | Non-'G' (good) signatures: ${bad_or_unsigned}"
}

for repo in "${REPOS[@]}"; do
  full_repo="${OWNER}/${repo}"
  echo "============================================================"
  echo "Target: ${full_repo}"
  echo "============================================================"

  if ! gh repo view "$full_repo" >/dev/null 2>&1; then
    echo "  [ERROR] Repository ${full_repo} not found or not accessible with current gh token."
    audit_local_gpg "$repo"
    continue
  fi

  apply_branch_protection "$full_repo" "$BRANCH"
  audit_remote_signatures "$full_repo" "$AUDIT_LIMIT"
  audit_local_gpg "$repo"
done

echo "============================================================"
echo "Completed branch protection enforcement and signature audit."
#!/usr/bin/env bash
set -euo pipefail

# Default GitHub owner/org; override via GH_OWNER env var or first argument
OWNER="${GH_OWNER:-${1:-re1Lucky365}}"
LOCAL_ROOT="${LOCAL_ROOT:-$PWD}"
BRANCH="${TARGET_BRANCH:-main}"
AUDIT_LIMIT="${AUDIT_LIMIT:-50}"

REPOS=(
  "adpBetty"
  "Master-Hub"
  "sovereign-global-law-hub"
  "master-legal-compendium"
  "Csv-to-openmetrics"
  "ghidra-mcp-repo-all-"
  "zapzap"
)

require_cmd() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "Error: required command '$1' not found in PATH." >&2
    exit 1
  }
}

require_cmd gh
require_cmd jq
require_cmd git

gh auth status >/dev/null 2>&1 || {
  echo "Error: GitHub CLI is not authenticated. Run 'gh auth login' first." >&2
  exit 1
}

apply_branch_protection() {
  local full_repo="$1"
  local branch="$2"

  echo "--- Applying branch protection: ${full_repo} (${branch}) ---"

  # Verify target branch exists; fall back to repo default branch if needed
  local target_branch="$branch"
  if ! gh api "repos/${full_repo}/branches/${target_branch}" >/dev/null 2>&1; then
    target_branch="$(gh api "repos/${full_repo}" --jq '.default_branch // empty')"
    if [[ -z "$target_branch" ]]; then
      echo "  [SKIP] Unable to determine default branch (repo may be empty or inaccessible)."
      return 0
    fi
    echo "  [INFO] Branch '${branch}' not found; using default branch '${target_branch}'."
  fi

  # PUT /repos/{owner}/{repo}/branches/{branch}/protection
  # Note: Signed commits are enforced via the dedicated required_signatures endpoint below.
  gh api --method PUT "repos/${full_repo}/branches/${target_branch}/protection" \
    --input - <<EOF >/dev/null
{
  "required_status_checks": null,
  "enforce_admins": true,
  "required_pull_request_reviews": {
    "dismiss_stale_reviews": true,
    "require_code_owner_reviews": false,
    "required_approving_review_count": 1
  },
  "restrictions": null,
  "required_linear_history": true,
  "allow_force_pushes": false,
  "allow_deletions": false,
  "block_creations": false,
  "required_conversation_resolution": true
}
EOF

  # Enforce required commit signatures on the protected branch
  gh api --method POST "repos/${full_repo}/branches/${target_branch}/protection/required_signatures" >/dev/null
  echo "  [OK] Branch protection and required signed commits enabled on '${target_branch}'."
}

audit_remote_signatures() {
  local full_repo="$1"
  local limit="$2"

  echo "--- Auditing GitHub commit verification: ${full_repo} (last ${limit} commits) ---"

  local commits_json
  if ! commits_json="$(gh api "repos/${full_repo}/commits?per_page=${limit}" 2>/dev/null)"; then
    echo "  [WARN] Could not fetch commits for ${full_repo}."
    return 0
  fi

  local total unsigned_count
  total="$(echo "$commits_json" | jq 'length')"
  unsigned_count="$(echo "$commits_json" | jq '[.[] | select(.commit.verification.verified != true)] | length')"

  echo "  Remote commits checked: ${total} | Unverified/Unsigned: ${unsigned_count}"

  if [[ "$unsigned_count" -gt 0 ]]; then
    echo "$commits_json" | jq -r '
      .[]
      | select(.commit.verification.verified != true)
      | "    [UNVERIFIED] \(.sha[0:8]) | \(.commit.author.date) | \(.commit.author.name) <\(.commit.author.email)> | reason=\(.commit.verification.reason) | \(.commit.message | split("\n")[0])"
    '
  fi
}

audit_local_gpg() {
  local repo_name="$1"
  local repo_path="${LOCAL_ROOT}/${repo_name}"

  if [[ ! -d "${repo_path}/.git" ]]; then
    echo "  [SKIP] Local git clone not found at ${repo_path}"
    return 0
  fi

  echo "--- Auditing local Git signatures: ${repo_path} ---"

  # Check local signing configuration
  local sign_flag gpg_format signing_key
  sign_flag="$(git -C "$repo_path" config --get commit.gpgsign || echo "unset")"
  gpg_format="$(git -C "$repo_path" config --get gpg.format || echo "openpgp")"
  signing_key="$(git -C "$repo_path" config --get user.signingkey || echo "unset")"
  echo "  Config: commit.gpgsign=${sign_flag} | gpg.format=${gpg_format} | user.signingkey=${signing_key}"

  # Inspect recent local commits using %G? (G=good, B=bad, U=good untrusted, X=expired, Y=expired key, R=revoked, E=error, N=no signature)
  local bad_or_unsigned=0
  while IFS='|' read -r oid sig_status author_info subject; do
    if [[ "$sig_status" != "G" ]]; then
      bad_or_unsigned=$((bad_or_unsigned + 1))
      echo "    [SIG=${sig_status}] ${oid:0:8} | ${author_info} | ${subject}"
    fi
  done < <(git -C "$repo_path" log -n "$AUDIT_LIMIT" --format='%H|%G?|%an <%ae>|%s')

  echo "  Local commits audited: up to ${AUDIT_LIMIT} | Non-'G' (good) signatures: ${bad_or_unsigned}"
}

for repo in "${REPOS[@]}"; do
  full_repo="${OWNER}/${repo}"
  echo "============================================================"
  echo "Target: ${full_repo}"
  echo "============================================================"

  if ! gh repo view "$full_repo" >/dev/null 2>&1; then
    echo "  [ERROR] Repository ${full_repo} not found or not accessible with current gh token."
    audit_local_gpg "$repo"
    continue
  fi

  apply_branch_protection "$full_repo" "$BRANCH"
  audit_remote_signatures "$full_repo" "$AUDIT_LIMIT"
  audit_local_gpg "$repo"
done

echo "============================================================"
echo "Completed branch protection enforcement and signature audit."
chmod +x enforce-gpg-and-protection.sh
GH_OWNER="re1Lucky365" LOCAL_ROOT="/path/to/repos" ./enforce-gpg-and-protection.sh
enforce-gpg-and-protection.sh
enforce-gpg-and-protection.shchmod +x enforce-gpg-and-protection.sh
GH_OWNER="re1Lucky365" LOCAL_ROOT="/path/to/repos" ./enforce-gpg-and-protection.sh
#!/usr/bin/env bash
set -euo pipefail

# Default GitHub owner/org; override via GH_OWNER env var or first argument
OWNER="${GH_OWNER:-${1:-re1Lucky365}}"
LOCAL_ROOT="${LOCAL_ROOT:-$PWD}"
BRANCH="${TARGET_BRANCH:-main}"
AUDIT_LIMIT="${AUDIT_LIMIT:-50}"

REPOS=(
  "adpBetty"
  "Master-Hub"
  "sovereign-global-law-hub"
  "master-legal-compendium"
  "Csv-to-openmetrics"
  "ghidra-mcp-repo-all-"
  "zapzap"
)

require_cmd() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "Error: required command '$1' not found in PATH." >&2
    exit 1
  }
}

require_cmd gh
require_cmd jq
require_cmd git

gh auth status >/dev/null 2>&1 || {
  echo "Error: GitHub CLI is not authenticated. Run 'gh auth login' first." >&2
  exit 1
}

apply_branch_protection() {
  local full_repo="$1"
  local branch="$2"

  echo "--- Applying branch protection: ${full_repo} (${branch}) ---"

  # Verify target branch exists; fall back to repo default branch if needed
  local target_branch="$branch"
  if ! gh api "repos/${full_repo}/branches/${target_branch}" >/dev/null 2>&1; then
    target_branch="$(gh api "repos/${full_repo}" --jq '.default_branch // empty')"
    if [[ -z "$target_branch" ]]; then
      echo "  [SKIP] Unable to determine default branch (repo may be empty or inaccessible)."
      return 0
    fi
    echo "  [INFO] Branch '${branch}' not found; using default branch '${target_branch}'."
  fi

  # PUT /repos/{owner}/{repo}/branches/{branch}/protection
  # Note: Signed commits are enforced via the dedicated required_signatures endpoint below.
  gh api --method PUT "repos/${full_repo}/branches/${target_branch}/protection" \
    --input - <<EOF >/dev/null
{
  "required_status_checks": null,
  "enforce_admins": true,
  "required_pull_request_reviews": {
    "dismiss_stale_reviews": true,
    "require_code_owner_reviews": false,
    "required_approving_review_count": 1
  },
  "restrictions": null,
  "required_linear_history": true,
  "allow_force_pushes": false,
  "allow_deletions": false,
  "block_creations": false,
  "required_conversation_resolution": true
}
EOF

  # Enforce required commit signatures on the protected branch
  gh api --method POST "repos/${full_repo}/branches/${target_branch}/protection/required_signatures" >/dev/null
  echo "  [OK] Branch protection and required signed commits enabled on '${target_branch}'."
}

audit_remote_signatures() {
  local full_repo="$1"
  local limit="$2"

  echo "--- Auditing GitHub commit verification: ${full_repo} (last ${limit} commits) ---"

  local commits_json
  if ! commits_json="$(gh api "repos/${full_repo}/commits?per_page=${limit}" 2>/dev/null)"; then
    echo "  [WARN] Could not fetch commits for ${full_repo}."
    return 0
  fi

  local total unsigned_count
  total="$(echo "$commits_json" | jq 'length')"
  unsigned_count="$(echo "$commits_json" | jq '[.[] | select(.commit.verification.verified != true)] | length')"

  echo "  Remote commits checked: ${total} | Unverified/Unsigned: ${unsigned_count}"

  if [[ "$unsigned_count" -gt 0 ]]; then
    echo "$commits_json" | jq -r '
      .[]
      | select(.commit.verification.verified != true)
      | "    [UNVERIFIED] \(.sha[0:8]) | \(.commit.author.date) | \(.commit.author.name) <\(.commit.author.email)> | reason=\(.commit.verification.reason) | \(.commit.message | split("\n")[0])"
    '
  fi
}

audit_local_gpg() {
  local repo_name="$1"
  local repo_path="${LOCAL_ROOT}/${repo_name}"

  if [[ ! -d "${repo_path}/.git" ]]; then
    echo "  [SKIP] Local git clone not found at ${repo_path}"
    return 0
  fi

  echo "--- Auditing local Git signatures: ${repo_path} ---"

  # Check local signing configuration
  local sign_flag gpg_format signing_key
  sign_flag="$(git -C "$repo_path" config --get commit.gpgsign || echo "unset")"
  gpg_format="$(git -C "$repo_path" config --get gpg.format || echo "openpgp")"
  signing_key="$(git -C "$repo_path" config --get user.signingkey || echo "unset")"
  echo "  Config: commit.gpgsign=${sign_flag} | gpg.format=${gpg_format} | user.signingkey=${signing_key}"

  # Inspect recent local commits using %G? (G=good, B=bad, U=good untrusted, X=expired, Y=expired key, R=revoked, E=error, N=no signature)
  local bad_or_unsigned=0
  while IFS='|' read -r oid sig_status author_info subject; do
    if [[ "$sig_status" != "G" ]]; then
      bad_or_unsigned=$((bad_or_unsigned + 1))
      echo "    [SIG=${sig_status}] ${oid:0:8} | ${author_info} | ${subject}"
    fi
  done < <(git -C "$repo_path" log -n "$AUDIT_LIMIT" --format='%H|%G?|%an <%ae>|%s')

  echo "  Local commits audited: up to ${AUDIT_LIMIT} | Non-'G' (good) signatures: ${bad_or_unsigned}"
}

for repo in "${REPOS[@]}"; do
  full_repo="${OWNER}/${repo}"
  echo "============================================================"
  echo "Target: ${full_repo}"
  echo "============================================================"

  if ! gh repo view "$full_repo" >/dev/null 2>&1; then
    echo "  [ERROR] Repository ${full_repo} not found or not accessible with current gh token."
    audit_local_gpg "$repo"
    continue
  fi

  apply_branch_protection "$full_repo" "$BRANCH"
  audit_remote_signatures "$full_repo" "$AUDIT_LIMIT"
  audit_local_gpg "$repo"
done

echo "============================================================"
echo "Completed branch protection enforcement and signature audit."
Skip to main contentAccessibility help
Seasonal Holidays 2026
complete personal information

AI Mode
All
Images
Videos
News
Shopping
Forums
More
Tools
AI Overview
Personal information—often called personally identifiable information (PII) or personal data—is any data that can identify you directly or link back to you when combined with other details. 

IBM
 +1
Because privacy frameworks like GDPR and NIST define it broadly, a "complete" picture of personal information spans several categories: 

Cloudflare
 +2
Core Identifiers: Full name, prior names or aliases, date and place of birth, and government IDs (Social Security number, driver's license, passport).
Contact & Household Data: Mailing and home addresses, phone numbers, email addresses, and household or family relationships.
Financial & Property Records: Bank and card accounts, credit reports, income, tax/property records, and ownership titles.
Technical & Online Identifiers: IP addresses, device IDs, MAC addresses, usernames, browsing/search history, and location data.
Sensitive & Biometric Data: Biometrics (fingerprints, facial scans), medical or health records, and employment or education details. 

Federal Trade Commission (.gov)
 +5
You can read more about how different frameworks classify these records in Wikipedia's Personal data article, or check what data brokers may already expose using Experian's Personal Privacy Scan. 

Wikipedia
 +1
Are you looking to audit and lock down your own exposed data, map out data categories for a system or app, or check what is stored in a specific account?

Wikipedia
Personal data - Wikipedia
Personal data, also known as personal information or personally identifiable information (PII), is any information related to an i...

Federal Trade Commission (.gov)
Protecting Personal Information - Federal Trade Commission
Track personal information through your business by talking with your sales department, information technology staff, human resour...


Coveron
What is personal information or personal data?
September 1, 2025 — # What is personal information? Examples of personal information Now that we've defined it, let's look at what counts as personal ...

Try without personalization







+3
Show more
Images
Personal Information | Study in the States
Personal Information | Study in the States

Study in the States - Homeland Security
Personal Information | Study in the States
Personal Information | Study in the States

Study in the States - Homeland Security
Personal Information: Definition and Examples (GDPR & CCPA)
Personal Information: Definition and Examples (GDPR & CCPA)

GDPR Local
Show more images
People also ask
What are 5 examples of personal information?
What should you include in your personal information?
Is an email address considered personal information?
What are examples of personal details?
What is personal information? | Personal data

Cloudflare
https://www.cloudflare.com › learning › privacy › what-i...
Personal information is any information that can identify a person, from someone's name and address to their device identifier and account number.
Personal data

Wikipedia
https://en.wikipedia.org › wiki › Personal_data
Personal data, also known as personal information or personally identifiable information (PII), is any information related to an identifiable person.Read more
Protecting Personal Information: A Guide for Business

Federal Trade Commission (.gov)
https://www.ftc.gov › documents › plain-language
PDF
Most companies keep sensitive personal information in their files—names, Social Security numbers, credit card, or other account data—that identifies customers ...
36 pages
What is Personal Information Across Major Privacy Laws

Iubenda
https://www.iubenda.com › Blog
Oct 27, 2026 — 1. Basic Personal Information · Full name. · Home address. · Email address. · Phone number. · Date of birth. · Gender. · Nationality.Read more
Examples of personal...
What is not considered...
What constitutes personal...
Personal Privacy Scan

Experian
https://www.experian.com › protection › personal-priva...
Get a free personal privacy scan and protect your online presence. Find out if any of your personal data is exposed online, and take control of your ...
Missing: complete ‎| Show results with: complete
Personal Information - Glossary | CSRC

NIST Computer Security Resource Center | CSRC (.gov)
https://csrc.nist.gov › glossary › term › personal_infor...
Information that can be used to distinguish or trace an individual's identity, either alone or when combined with other information
Videos
Protecting your personal information
YouTube · FOX 2 St. Louis
Jan 29, 2026
YouTube · FOX 2 St. Louis

3:21
Keep your data private by checking privacy settings on devices/apps, being careful with public Wi-Fi, and deleting unused apps.
Your Personal Data Is Online — Here's How to Remove It
YouTube · Michelle The Creator
Jan 11, 2026
YouTube · Michelle The Creator

6:31
Learn how to remove your personal data from the internet, reduce your digital footprint, and protect yourself from scams.
Your private information is probably online. Here's how you can ...
KCCI · Courtenay Tucker
Jan 22, 2026
KCCI · Courtenay Tucker

Personal info like phone numbers, addresses, and relatives' names can be online. Protect yourself by using Google's "results about you" tool, opting out of data broker sites, and limiting future exposure.
View all
What is Personally Identifiable Information (PII)?

IBM
https://www.ibm.com › think › topics › pii
PII is any personal data connected to a specific individual that can be used to uncover their identity, such as social security numbers, full names and ...
People also search for
Personal information list
Personal information meaning
My personal information
Personal information data
Personal information of a person
Personal information in data privacy
Personal information online
Example of personal information about yourself
1	
2
3
4
5
6
7
8
9
10
Next
Results are personalized
-
Try without personalization
Cedar Hall, Evansville, IN - Based on your places (Work)
 - Update location
Help
Send feedback
Privacy
Terms127.0.0.1ssh.github.comapply-branch-protection.shaudit-gpg-signatures.shcommits.shbuild-bundle.shHere is the master architecture for your "One Way In, No Way Out" platforms and global data pipelines under the adpBetty framework (aligned with your Zero-Trust Data Execution and master repository custody specifications).
1. Master Architecture Overview
Your One Way In, No Way Out system structures data custody, cryptographic provenance, host isolation, and multi-repository mirroring into four coordinated layers across your GitHub accounts (re1Lucky365 and adpsnake7-beep) and authorized primary hardware (Samsung Galaxy S23 FE / SM-S711U).
 * Principal & Custody Scope: Governed for Robert Edward Evans and WK Precision Enterprise LLC, retaining only artifacts, commits, and records verified against your authorized identities and custody rules.
 * Core Repositories: adpBetty, adpBetty-core, Master-Hub, sovereign-global-law-hub, master-legal-compendium, Csv-to-openmetrics, ghidra-mcp-repo-all-, and zapzap.
 * Continuity & Formats: Built around open, auditable formats (UTF-8, Markdown, CSV, JSON, SQLite WAL, and zstd) with deterministic builds and mirrored synchronization.
2. Core Pipeline Layers
| Layer / Pipeline | Mode | Key Controls & Mechanisms | Mapped Scripts & Workflows |
|---|---|---|---|
| Ingestion & Vault Packaging | One Way In | Authorized owner verification; manifest schema/path validation; dual SHA-256 and SHA-512 checksums; deterministic tar + zstd compression; Fernet encryption with PBKDF2HMAC-SHA256 (150,000 iterations, unique salt); SQLite WAL transaction ledger logging. | scripts/validate-manifest.sh, scripts/build-bundle.sh, scripts/one_way_ingest.py, .github/workflows/one-way-pipeline.yml. |
| Git Provenance & Branch Rules | No Way Out | GPG signature verification on commits/tags; GitHub branch protection enforcing signed commits, linear history, no force pushes, and no branch/tag deletions. | scripts/verify_gpg_commits.sh, scripts/audit-gpg-signatures.sh, scripts/apply-branch-protection.sh, .github/workflows/zero-trust-gate.yml. |
| Host & Network Containment | No Way Out | Default-deny UFW inbound/outbound rules with explicit allow-lists (22/tcp, 443/tcp, 53/udp), IPV6=yes, SSH-over-443 (ssh.github.com) support, and Docker 127.0.0.1 / DOCKER-USER protections. | scripts/enforce-containment.sh. |
| Endpoint Drift, Entropy & Audits | Continuous Audit | Scheduled integrity sweeps (0 12 */3 * *), file baseline drift checks (sha256, size, mode, mtime_ns), signature/Shannon entropy checks (clamscan + entropy thresholds), and repository mirroring across re1Lucky365 and adpsnake7-beep. | scripts/variability_scanner.py, scripts/malware_scanner_adapter.py, scripts/master_control.py, .github/workflows/endpoint-integrity-audit.yml, .github/workflows/backup-sync.yml. |
3. Repository Layout & Operational Flow
Every managed repository follows a standardized layout to keep governance, automation, and documentation uniform:
<repo>/
├── .github/
│   └── workflows/
│       ├── one-way-pipeline.yml
│       ├── master-control.yml
│       ├── zero-trust-gate.yml
│       ├── endpoint-integrity-audit.yml
│       └── backup-sync.yml
├── docs/
│   ├── architecture.md
│   └── recovery-checklist.md
├── scripts/
│   ├── validate-manifest.sh
│   ├── build-bundle.sh
│   ├── one_way_ingest.py
│   ├── master_control.py
│   ├── apply-branch-protection.sh
│   ├── enforce-containment.sh
│   ├── verify_gpg_commits.sh
│   ├── audit-gpg-signatures.sh
│   ├── variability_scanner.py
│   └── malware_scanner_adapter.py
└── README.md

Standard Execution Sequence
 * Validate & Hash ("One Way In"): Verify principal custody, run validate-manifest.sh, and compute SHA-256 and SHA-512 digests before packaging.
 * Compress & Encrypt: Build the deterministic zstd bundle (build-bundle.sh), seal with Fernet + PBKDF2HMAC (one_way_ingest.py), and commit metadata to the SQLite WAL ledger.
 * Sign, Protect & Contain ("No Way Out"): Enforce GPG-signed commits, branch protection rulesets (apply-branch-protection.sh), and UFW containment (enforce-containment.sh).
 * Audit & Mirror: Run endpoint-integrity-audit.yml and backup-sync.yml to verify drift, entropy, signatures, and mirror health across repositories.
Would you like to generate or update a specific script or workflow for your adpBetty master pipeline next—such as master_control.py, one-way-pipeline.yml, or a batch sync/verification script across your repositories?
validate-manifest.shYes all complete master data pipelines blueprint(251) 651-8680i1qbE>6Iv$^-~%hP_tx(hackers keyboard arifhosenbelal42@gmail.com{
  "platform": "GitHub",
  "profile": {
    "username": "arifhosenbelal42-a11y",
    "display_name": "Arif Belal",
    "bio": "Alll active help",
    "email": "arifhosenbelal42@gmail.com",
    "public_repository_count": 12,
    "footer_copyright": "© 2026 GitHub, Inc."
  },
  "repositories": [
    {
      "name": "Arif",
      "visibility": "Public",
      "description": null,
      "forked_from": null,
      "primary_language": "JavaScript",
      "stars": 1,
      "license": "MIT License",
      "last_updated": "Updated last week"
    },
    {
      "name": "Arif-Belal",
      "visibility": "Public",
      "description": null,
      "forked_from": null,
      "primary_language": null,
      "stars": 1,
      "license": "Apache License 2.0",
      "last_updated": "Updated on Mar 3"
    },
    {
      "name": "Arif-Belal-",
      "visibility": "Public",
      "description": null,
      "forked_from": null,
      "primary_language": null,
      "stars": null,
      "license": "Apache License 2.0",
      "last_updated": "Updated last week"
    },
    {
      "name": "Arif-Hosen-Belal",
      "visibility": "Public",
      "description": null,
      "forked_from": null,
      "primary_language": null,
      "stars": 1,
      "license": null,
      "last_updated": "Updated 2 weeks ago"
    },
    {
      "name": "Arifbelal",
      "visibility": "Public",
      "description": null,
      "forked_from": null,
      "primary_language": null,
      "stars": null,
      "license": null,
      "last_updated": "Updated last week"
    },
    {
      "name": "crispy-sniffle",
      "visibility": "Public",
      "description": null,
      "forked_from": null,
      "primary_language": null,
      "stars": null,
      "license": "Apache License 2.0",
      "last_updated": "Updated last week"
    },
    {
      "name": "go",
      "visibility": "Public",
      "description": "The Go programming language",
      "forked_from": "golang/go",
      "primary_language": "Go",
      "stars": 1,
      "license": "BSD 3-Clause \"New\" or \"Revised\" License",
      "last_updated": "Updated last week"
    },
    {
      "name": "miniature-fiesta",
      "visibility": "Public",
      "description": null,
      "forked_from": null,
      "primary_language": null,
      "stars": 1,
      "license": null,
      "last_updated": "Updated 2 weeks ago"
    },
    {
      "name": "miniature-potato",
      "visibility": "Public",
      "description": "Arif Belal",
      "forked_from": null,
      "primary_language": null,
      "stars": 1,
      "license": null,
      "last_updated": "Updated last week"
    },
    {
      "name": "Mohammad",
      "visibility": "Public",
      "description": null,
      "forked_from": null,
      "primary_language": null,
      "stars": null,
      "license": null,
      "last_updated": "Updated last week"
    },
    {
      "name": "stunning-robot",
      "visibility": "Public",
      "description": null,
      "forked_from": null,
      "primary_language": null,
      "stars": null,
      "license": "Apache License 2.0",
      "last_updated": "Updated last week"
    },
    {
      "name": "vite",
      "visibility": "Public",
      "description": "Next generation frontend tooling. It's fast!",
      "forked_from": "vitejs/vite",
      "primary_language": "TypeScript",
      "stars": 1,
      "license": "MIT License",
      "last_updated": "Updated on Jul 30"
    }
  ]
}
provenance-manifest.pyTERMS.mdINFO.mdPOLICY.md * Enable GitHub Actions under Settings → Pages.
   """
files_to_write = {
f"{base}/data/artworks.json": json.dumps(artworks, indent=2) + "\n",
f"{base}/index.html": index_html,
f"{base}/css/gallery.css": gallery_css,
f"{base}/js/crypto-shield.js": crypto_shield_js,
f"{base}/js/gallery.js": gallery_js,
f"{base}/legal/PRIVACY_AND_CONFIDENTIALITY_POLICY.md": privacy_md,
f"{base}/legal/DO_NOT_SELL_MY_INFO.md": dns_md,
f"{base}/legal/COPYRIGHT_AND_DMCA_POLICY.md": copyright_md,
f"{base}/legal/NON_DISCRIMINATION_AND_TERMS.md": nondiscrim_md,
f"{base}/security/provenance-manifest.py": provenance_py,
f"{base}/security/wireguard-caddy-hardening.conf": wg_caddy_conf,
f"{base}/robots.txt": robots_txt,
f"{base}/.github/workflows/pages.yml": pages_yml,
f"{base}/README.md": readme_md,
}
for path, content in files_to_write.items():
with open(path, "w", encoding="utf-8") as f:
f.write(content)
zip_name = "brandy-lynn-snyder-ai-art-store-gallery.zip"
with zipfile.ZipFile(zip_name, "w", zipfile.ZIP_DEFLATED) as zf:
for root, _, files in os.walk(base):
for file in files:
full_path = os.path.join(root, file)
arcname = os.path.relpath(full_path, ".")
zf.write(full_path, arcname)
print("Generated ZIP:", zip_name)

```text?code_stdout&code_event_index=1
Generated ZIP: brandy-lynn-snyder-ai-art-store-gallery.zip


The complete repository package has been updated and rebranded to Brandy Lynn Snyder's AI Art Store Gallery (brandy-lynn-snyder-ai-art-store-gallery.zip):
What Was Updated
 * Repository & Archive Name: Renamed to brandy-lynn-snyder-ai-art-store-gallery across the root directory, ZIP bundle, GitHub Actions workflow, and deployment guide.
 * Storefront & Metadata (index.html, js/gallery.js): Updated page <title>, main header, hero copy, pricing/license headers, encrypted bid payload metadata, and footer copyright notices to Brandy Lynn Snyder's AI Art Store Gallery.
 * Legal & Security Suite (legal/*, security/*): Updated all four statutory policy documents (PRIVACY_AND_CONFIDENTIALITY_POLICY.md, DO_NOT_SELL_MY_INFO.md, COPYRIGHT_AND_DMCA_POLICY.md, and NON_DISCRIMINATION_AND_TERMS.md), the SHA-256 provenance manifest script, and the WireGuard/Caddy hardening blueprint to reflect Brandy Lynn Snyder's AI Art Store Gallery.
brandy-lynn-snyder-ai-gallery-starter.zip
```text?code_stdout&code_event_index=2
Created ZIP: brandy-lynn-snyder-ai-gallery-starter.zipre1Lucky365
```text?code_stdout&code_event_index=1
Traceback (most recent call last):
  File "<xbox-string>", line 47, in <module>
    with open("brandy-lynn-snyder-ai-gallery/data/artworks.json", "w", encoding="utf-8") as f:
FileNotFoundError: [Errno 2] No such file or directory: 'brandy-lynn-snyder-ai-gallery/data/artworks.json'# Harbor
[![CI](https://github.com/goharbor/harbor/actions/workflows/CI.yml/badge.svg)](https://github.com/goharbor/harbor/actions/workflows/CI.yml)
[![Go Report Card](https://goreportcard.com/badge/github.com/goharbor/harbor)](https://goreportcard.com/report/github.com/goharbor/harbor)
[![Coverage Status](https://codecov.io/gh/goharbor/harbor/branch/main/graph/badge.svg)](https://codecov.io/gh/goharbor/harbor)
[![CII Best Practices](https://bestpractices.coreinfrastructure.org/projects/2095/badge)](https://bestpractices.coreinfrastructure.org/projects/2095)
[![Codacy Badge](https://app.codacy.com/project/badge/Grade/792fe1755edc4d6e91f4c3469f553389)](https://www.codacy.com/gh/goharbor/harbor/dashboard?utm_source=github.com&amp;utm_medium=referral&amp;utm_content=goharbor/harbor&amp;utm_campaign=Badge_Grade)
![Code scanning - action](https://github.com/goharbor/harbor/workflows/Code%20scanning%20-%20action/badge.svg)
![OCI Distribution Conformance Tests](https://github.com/goharbor/harbor/workflows/CONFORMANCE_TEST/badge.svg)
[![FOSSA Status](https://app.fossa.com/api/projects/git%2Bgithub.com%2Fgoharbor%2Fharbor.svg?type=shield)](https://app.fossa.com/projects/git%2Bgithub.com%2Fgoharbor%2Fharbor?ref=badge_shield)
[![Helm Chart on Artifact Hub](https://img.shields.io/endpoint?url=https://artifacthub.io/badge/repository/harbor)](https://artifacthub.io/packages/helm/harbor/harbor)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/goharbor/harbor/badge)](https://scorecard.dev/viewer/?uri=github.com/goharbor/harbor)
<br>

|![notification](https://raw.githubusercontent.com/goharbor/website/master/docs/img/readme/bell-outline-badged.svg)Community Meeting|
|------------------|
|The Harbor Project holds bi-weekly community calls in two different timezones. To join the community calls or to watch previous meeting notes and recordings, please visit the [meeting schedule](https://github.com/goharbor/community/blob/master/MEETING_SCHEDULE.md).|

<br><br>

**Note**: The `main` branch may be in an *unstable or even broken state* during development.
Please use [releases](https://github.com/goharbor/harbor/releases) instead of the `main` branch in order to get a stable set of binaries.

<img alt="Harbor" src="https://raw.githubusercontent.com/goharbor/website/master/docs/img/readme/harbor_logo.png">

Harbor is an open source trusted cloud native registry project that stores, signs, and scans content. Harbor extends the open source Docker Distribution by adding the functionalities usually required by users such as security, identity and management. Having a registry closer to the build and run environment can improve the image transfer efficiency. Harbor supports replication of images between registries, and also offers advanced security features such as user management, access control and activity auditing.

Harbor is hosted by the [Cloud Native Computing Foundation](https://cncf.io) (CNCF). If you are an organization that wants to help shape the evolution of cloud native technologies, consider joining the CNCF. For details about who is involved and how Harbor plays a role, read the CNCF
[announcement](https://www.cncf.io/blog/2018/07/31/cncf-to-host-harbor-in-the-sandbox/).

## Features

* **Cloud native registry**: With support for both container images and [Helm](https://helm.sh) charts, Harbor serves as registry for cloud native environments like container runtimes and orchestration platforms.
* **Role based access control**: Users access different repositories through 'projects' and a user can have different permission for images or Helm charts under a project.
* **Policy based replication**: Images and charts can be replicated (synchronized) between multiple registry instances based on policies with using filters (repository, tag and label). Harbor automatically retries a replication if it encounters any errors. This can be used to assist loadbalancing, achieve high availability, and facilitate multi-datacenter deployments in hybrid and multi-cloud scenarios.
* **Vulnerability Scanning**: Harbor scans images regularly for vulnerabilities and has policy checks to prevent vulnerable images from being deployed.
* **LDAP/AD support**: Harbor integrates with existing enterprise LDAP/AD for user authentication and management, and supports importing LDAP groups into Harbor that can then be given permissions to specific projects.
* **OIDC support**: Harbor leverages OpenID Connect (OIDC) to verify the identity of users authenticated by an external authorization server or identity provider. Single sign-on can be enabled to log into the Harbor portal.
* **Image deletion & garbage collection**: System administrators can run garbage collection jobs so that images (dangling manifests and unreferenced blobs) can be deleted and their space can be freed up periodically.
* **Graphical user portal**: User can easily browse, search repositories and manage projects.
* **Auditing**: All the operations to the repositories are tracked through logs.
* **RESTful API**: RESTful APIs are provided to facilitate administrative operations, and are easy to use for integration with external systems. An embedded Swagger UI is available for exploring and testing the API.
* **Easy deployment**: Harbor can be deployed via Docker compose as well Helm Chart, and a Harbor Operator was added recently as well.

## Architecture

For learning the architecture design of Harbor, check the document [Architecture Overview of Harbor](https://github.com/goharbor/harbor/wiki/Architecture-Overview-of-Harbor).

## API

* Harbor RESTful API: The APIs for most administrative operations of Harbor and can be used to perform integrations with Harbor programmatically.
  * Part 1: [New or changed APIs](https://editor.swagger.io/?url=https://raw.githubusercontent.com/goharbor/harbor/main/api/v2.0/swagger.yaml)

## Install & Run
**System requirements:**

**On a Linux host:** docker 20.10.10-ce+ and docker-compose 1.18.0+.

Download binaries of **[Harbor release ](https://github.com/goharbor/harbor/releases)** and follow **[Installation & Configuration Guide](https://goharbor.io/docs/latest/install-config/)** to install Harbor.

If you want to deploy Harbor on Kubernetes, please use the **[Harbor chart](https://github.com/goharbor/harbor-helm)**.

Refer to the **[documentation](https://goharbor.io/docs/)** for more details on how to use Harbor.
### Verifying Release Signatures
Starting with v2.15.0, Harbor release artifacts are cryptographically signed using Cosign to ensure authenticity and integrity.

Download the installers and signature bundles from the Harbor releases page.

#### Quick Verification
```bash
# Install Cosign (v2.0+)
brew install sigstore/tap/cosign

# Verify signature
cosign verify-blob \
  --bundle harbor-offline-installer-v2.15.0.tgz.sigstore.json \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com \
  --certificate-identity-regexp '^https://github.com/goharbor/harbor/.github/workflows/publish_release.yml@refs/tags/v.*$' \
  harbor-offline-installer-v2.15.0.tgz
```
- *Expected output:* Verified OK

- *Full verification guide:* [docs/signature-verification.md](docs/signature-verification.md)

## OCI Distribution Conformance Tests

Check the OCI distribution conformance tests [report](https://storage.googleapis.com/harbor-conformance-test/report.html) of Harbor.

## Compatibility

The [compatibility list](https://goharbor.io/docs/edge/install-config/harbor-compatibility-list/) document provides compatibility information for the Harbor components.

* [Replication adapters](https://goharbor.io/docs/edge/install-config/harbor-compatibility-list/#replication-adapters)
* [OIDC adapters](https://goharbor.io/docs/edge/install-config/harbor-compatibility-list/#oidc-adapters)
* [Scanner adapters](https://goharbor.io/docs/edge/install-config/harbor-compatibility-list/#scanner-adapters)

## Community

* **Twitter:** [@project_harbor](https://twitter.com/project_harbor)
* **User Group:** Join Harbor user email group: [harbor-users@lists.cncf.io](https://lists.cncf.io/g/harbor-users) to get update of Harbor's news, features, releases, or to provide suggestion and feedback.
* **Developer Group:** Join Harbor developer group: [harbor-dev@lists.cncf.io](https://lists.cncf.io/g/harbor-dev) for discussion on Harbor development and contribution.
* **Slack:** Join Harbor's community for discussion and ask questions: [Cloud Native Computing Foundation](https://slack.cncf.io/), channel: [#harbor](https://cloud-native.slack.com/messages/harbor/) and [#harbor-dev](https://cloud-native.slack.com/messages/harbor-dev/)

## Demos

* **[Live Demo](https://demo.goharbor.io)** - A demo environment with the latest Harbor stable build installed. For additional information please refer to [this page](https://goharbor.io/docs/latest/install-config/demo-server/).
* **[Video Demos](https://github.com/goharbor/harbor/wiki/Video-demos-for-Harbor)** - Demos for Harbor features and continuously updated.

## Partners and Users

For a list of users, please refer to [ADOPTERS.md](ADOPTERS.md).

## Security

### Security Audit

A third party security audit was performed by Cure53 in October 2019. You can see the full report [here](https://goharbor.io/docs/2.0.0/security/Harbor_Security_Audit_Oct2019.pdf).

### Reporting security vulnerabilities

If you've found a security related issue, a vulnerability, or a potential vulnerability in Harbor, do not file a public issue. Report it privately via [GitHub private vulnerability reporting](https://github.com/goharbor/harbor/security/advisories/new): open the
[Security tab](https://github.com/goharbor/harbor/security) and click **Report a vulnerability**. The Harbor Security Team will acknowledge your report, and will follow up in the advisory
thread once we've identified the issue positively or negatively.

For further details please see our complete [security release process](SECURITY.md).

## License

Harbor is available under the [Apache 2 license](LICENSE).

This project uses open source components which have additional licensing terms.  The official docker images and licensing terms for these open source components can be found at the following locations:

* Photon OS 1.0: [docker image](https://hub.docker.com/_/photon/), [license](https://github.com/vmware/photon/blob/master/COPYING)


## Fossa Status

[![FOSSA Status](https://app.fossa.com/api/projects/git%2Bgithub.com%2Fgoharbor%2Fharbor.svg?type=large)](https://app.fossa.com/projects/git%2Bgithub.com%2Fgoharbor%2Fharbor?ref=badge_large)
