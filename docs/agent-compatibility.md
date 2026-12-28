# Agent compatibility

Flight Recorder reads saved files locally. Use an agent's native export when you
already have a run. Use the optional observers for Hermes or OpenClaw when you
need hook events such as tool requests, approvals, or model timing.

## Try the same check across agents

From the repository root, run the synthetic release-code scenario. It requires
both the code returned by a tool and the code in the final answer.

```bash
python -m flightrecorder run \
  --scenario examples/agent_traces/release_code.json \
  --trace fixtures/agents/openclaw-events.jsonl \
  --out runs/release-code --fail-on-score
python -m flightrecorder validate --run runs/release-code --strict
```

Substitute any file in [fixtures/agents](../fixtures/agents) to score another
format. Open `runs/release-code/report.html` to see which events satisfied the
assertions. The examples are synthetic and require no agent, network, or API key.

## Compatibility matrix

These are the release contracts checked on 2026-12-27. Every row has an
offline importer. The two SDK checks used synthetic events without a live
model, Gateway, user profile, or provider. The CLI streams were tested with
fixtures, without launching the agents.

| Agent and release | Input and explicit `--format` | Verification |
| --- | --- | --- |
| [OpenClaw 2026.12.21](https://github.com/openclaw/openclaw/releases/tag/v2026.12.21) | Observer `openclaw_jsonl`, exported events `openclaw_trajectory_jsonl`, branch or legacy transcript `openclaw_session`, answer summary `openclaw_agent_json` | CLI validation, lint and runtime inspection of 17 hooks on Node 24.24.0, simulated hook delivery and native export tests |
| [Hermes Agent 1.1.1](https://github.com/NousResearch/hermes-agent/releases/tag/v1.1.1) | Session export `hermes_session_jsonl`, observer `observer_jsonl`, ShareGPT-style trajectory `trajectory_jsonl` | Python SDK TestHost, plugin declaration and manifest checks, legacy registration and session fixtures |
| [Codex CLI 0.180.0](https://github.com/openai/codex/releases/tag/rust-v0.180.0) | [Exec JSONL](https://developers.openai.com/codex/noninteractive/) `codex_jsonl` | Command start and completion, failed turns, final messages |
| [Claude Code 2.1.358](https://github.com/anthropics/claude-code/releases/tag/v2.1.358) | [Streaming JSON](https://code.claude.com/docs/en/headless) `claude_code_jsonl` | Tool-use and tool-result blocks, final reply, result status |
| [Gemini CLI 0.74.1](https://github.com/google-gemini/gemini-cli/releases/tag/v0.74.1) | [Streaming JSON](https://geminicli.com/docs/cli/headless/) `gemini_cli_jsonl` | Assistant deltas, interleaved tool IDs, run status |
| [OpenCode 2.6.7](https://github.com/anomalyco/opencode/releases/tag/v2.6.7) | [Run JSON](https://github.com/anomalyco/opencode/blob/v2.6.7/packages/cli/src/run/noninteractive.ts) `opencode_jsonl` | Tool parts, step boundaries, visible output, failures |

The existing Coven, mock, ATOF, ATIF and normalized JSON inputs remain
available. Use `--format` on `normalize`, `run`, or `replay` to disambiguate a
stream missing its identifying header. For example, Claude Code and Coven
share several event names. A Claude initialization frame or a transcript with
Claude session and parent UUIDs distinguishes them.

## Capture or export

Treat raw files as sensitive. Keep them outside version control and restrict
access to their directory. Export one session per file. Capture stdout only,
since command diagnostics on stderr can break JSONL. The following agent
commands are optional. Running new agent tasks can execute tools, change
files or use paid models according to the host's configuration.

### OpenClaw

For an existing session, use the [trajectory export](https://docs.openclaw.ai/cli/sessions).
Replace the key with the one from `openclaw sessions list --json`.

```bash
openclaw sessions export-trajectory --session-key "agent:main:demo" --workspace . --output review
python -m flightrecorder normalize \
  --trace .openclaw/trajectory-exports/review/events.jsonl \
  --out runs/openclaw-normalized.json
```

Use `events.jsonl` for runtime events plus the projected transcript. A tool may
appear in the assistant message, runtime, and transcript. The importer uses the
call ID to avoid counting the same action repeatedly. For the selected branch
alone, pass `session-branch.json`. Existing session-header JSONL files are also
accepted. Keep the files separate.

[Agent command](https://docs.openclaw.ai/cli/agent) output from
`openclaw agent exec --json` or `openclaw agent --agent main --message "..." --json`
can be saved to a `.json` file. It supplies the visible final response and
available run metadata. A summary of tool counts cannot satisfy an assertion
that requires an actual tool call or result. For ongoing hook capture, see the
[Gateway plugin](../plugins/openclaw/flight_recorder/README.md).

### Hermes Agent

```bash
hermes sessions export ./session.jsonl --session-id "$SESSION_ID" --format jsonl --redact
python -m flightrecorder normalize --trace ./session.jsonl --out runs/hermes-normalized.json
```

The session importer reads role-tagged messages, OpenAI-style tool calls and
linked results. Hermes' `--format trace` export uses Claude-style message
records and is imported as `claude_code_jsonl`. For ongoing capture, see the
[Hermes observer setup](../DEPLOYMENT.md#live-hermes-collection).

### Coding agents

The commands below start new tasks. Choose the relevant command and use a
disposable workspace. The example prompt assumes a synthetic `status.txt`
containing `READY-42`.

```bash
umask 077
task='Read status.txt and report the release code.'
codex exec --json "$task" > codex.jsonl
claude -p "$task" --output-format stream-json --verbose > claude.jsonl
gemini -p "$task" --output-format stream-json > gemini.jsonl
opencode run --format json "$task" > opencode.jsonl
```

Use `python -m flightrecorder normalize --trace codex.jsonl --out runs/codex.json`
or supply the trace directly to `run`. A partial stream can have unknown
completion. Missing tool results and missing governance metadata remain missing.
CLI normalization redacts credentials by default. Review the output before
sharing it. The harness `publish-trace` command copies its source files for
replay, so only use reviewed inputs for a portable bundle.

## Recheck compatibility

```bash
python -m unittest tests.test_agent_traces tests.test_hermes_observer tests.test_openclaw_integration
npm --prefix plugins/openclaw/flight_recorder test
```

The Hermes TestHost case runs when `hermes_sdk` is available on the Python
path. The Node tests normally isolate the entry helper. With OpenClaw installed
where the plugin resolves it, set `HFR_TEST_OPENCLAW_SDK=1` to require the
actual helper. For full runtime verification with a local mock model, follow
the separate [live smoke instructions](../DEPLOYMENT.md#live-runtime-smoke).
