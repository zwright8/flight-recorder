# Flight Recorder OpenClaw Plugin

This read-only collector records Gateway hooks as bounded JSONL. For an
existing run, you can also [import an exported trajectory](../../../docs/agent-compatibility.md#openclaw)
without installing the plugin.

OpenClaw 2026.12.21 on Node 24.24.0 validated the plugin and loaded all 17
hooks in an isolated CLI inspection. To check a checkout without installing
the plugin, run `openclaw plugins validate --root plugins/openclaw/flight_recorder --json`.

From the repository root, review the plugin and the conversation access
permission before enabling it in the selected Gateway.

```bash
openclaw plugins install plugins/openclaw/flight_recorder --link
openclaw plugins enable flight-recorder

openclaw config patch --stdin <<'JSON'
{
  "plugins": {
    "entries": {
      "flight-recorder": {
        "enabled": true,
        "hooks": { "allowConversationAccess": true },
        "config": { "outputDir": ".hfr-openclaw" }
      }
    }
  }
}
JSON

openclaw plugins inspect flight-recorder --runtime --json
openclaw gateway run
```

In another terminal, choose an agent and session key for a test run.
The output directory is relative to the Gateway process unless you configure
an absolute path. The Gateway environment variables
`OPENCLAW_FLIGHT_RECORDER_OUTPUT_DIR` and
`OPENCLAW_FLIGHT_RECORDER_MAX_FIELD_CHARS` override the plugin settings.

```bash
openclaw agent --session-key "agent:main:demo" --message "hello" --json
ls .hfr-openclaw/*.openclaw.jsonl
```

Set `CAPTURED_TRACE` to the matching file and normalize it locally.

```bash
flightrecorder normalize \
  --trace "$CAPTURED_TRACE" \
  --format openclaw_jsonl \
  --out runs/openclaw-normalized.json
```

The plugin observes OpenClaw hook payloads and appends bounded JSONL rows. It
does not block, rewrite, approve, or deny agent actions.

Conversation hook access is required to capture prompts and final answers. Raw
`.openclaw.jsonl` files should be treated as sensitive traces.
