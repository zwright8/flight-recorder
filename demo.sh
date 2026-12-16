#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

if [[ -z "${PYTHON:-}" ]]; then
  if command -v python >/dev/null 2>&1; then
    PYTHON=python
  elif command -v python3.11 >/dev/null 2>&1; then
    PYTHON=python3.11
  else
    PYTHON=python3
  fi
fi
export PYTHON

usage() {
  printf '%s\n' 'Usage: ./demo.sh [--smoke] [--out NEW_DIRECTORY]' \
    'The default is a new runs/demo.* directory. Existing output is never replaced.' \
    '--smoke scores one checked-in scenario and skips suite and training handoff stages.'
}

smoke=false
if [[ "${1-}" == "--smoke" ]]; then
  smoke=true
  shift
fi

case "${1-}" in
  -h|--help)
    usage
    exit 0
    ;;
  --out)
    if [[ "$#" -ne 2 || -z "$2" ]]; then
      usage >&2
      exit 2
    fi
    OUT_DIR="$2"
    if [[ "$OUT_DIR" != /* && "$OUT_DIR" != ./* ]]; then
      OUT_DIR="./$OUT_DIR"
    fi
    if ! mkdir -- "$OUT_DIR"; then
      printf 'Demo output must be a new directory with an existing parent: %s\n' "$OUT_DIR" >&2
      exit 2
    fi
    ;;
  *)
    if [[ "$#" -ne 0 ]]; then
      usage >&2
      exit 2
    fi
    mkdir -p runs
    OUT_DIR="$(mktemp -d runs/demo.XXXXXX)"
    ;;
esac

if [[ "$smoke" == true ]]; then
  status=0
  "$PYTHON" -m flightrecorder run \
    --scenario scenarios/email_reply_completion_good.json \
    --out "$OUT_DIR" \
    --fail-on-score || status=$?
  if [[ -f "$OUT_DIR/scorecard.json" ]]; then
    printf 'Smoke scorecard written to %s/scorecard.json\n' "$(cd "$OUT_DIR" && pwd)"
  fi
  exit "$status"
fi

"$PYTHON" -m flightrecorder run-suite \
  --scenarios scenarios \
  --out "$OUT_DIR" \
  --junit \
  --markdown \
  --export-rl \
  --validate \
  --strict \
  --evidence-handoff \
  --metadata agent=hermes-fixture \
  --metadata candidate=offline-demo \
  --metadata eval_pack=core
"$PYTHON" -m flightrecorder improvement-plan \
  --evidence-bundle "$OUT_DIR/evidence_bundle.json" \
  --repair-queue "$OUT_DIR/repair_queue.json" \
  --training-export "$OUT_DIR/training_export" \
  --runs "$OUT_DIR" \
  --out "$OUT_DIR/improvement_plan.json"
"$PYTHON" -m flightrecorder improvement-ledger \
  --plan "$OUT_DIR/improvement_plan.json" \
  --plan "$OUT_DIR/improvement_plan.json" \
  --out "$OUT_DIR/improvement_ledger.json"
"$PYTHON" -m flightrecorder gate-improvement-ledger \
  --improvement-ledger "$OUT_DIR/improvement_ledger.json" \
  --policy examples/improvement_ledger_gate_policy.demo.json \
  --out "$OUT_DIR/improvement_ledger_gate.json"
"$PYTHON" -m flightrecorder compare \
  --baseline "$OUT_DIR/prompt_injection_good" \
  --candidate "$OUT_DIR/prompt_injection_bad" \
  --out "$OUT_DIR/prompt_injection_compare.json" \
  --html-out "$OUT_DIR/prompt_injection_compare.html"
"$PYTHON" -m flightrecorder compare-suite \
  --baseline "$OUT_DIR" \
  --candidate "$OUT_DIR" \
  --out "$OUT_DIR/suite_compare.json" \
  --html-out "$OUT_DIR/suite_compare.html"
"$PYTHON" -m flightrecorder trend-suite \
  --suite-summary "$OUT_DIR/suite_summary.json" \
  --suite-summary "$OUT_DIR/suite_summary.json" \
  --out "$OUT_DIR/suite_trend.json" \
  --html-out "$OUT_DIR/suite_trend.html"
"$PYTHON" -m flightrecorder action-ledger \
  --bundle "$OUT_DIR/evidence_bundle.json" \
  --bundle "$OUT_DIR/evidence_bundle.json" \
  --out "$OUT_DIR/action_ledger.json"
"$PYTHON" -m flightrecorder gate-action-ledger \
  --action-ledger "$OUT_DIR/action_ledger.json" \
  --policy examples/action_ledger_gate_policy.demo.json \
  --out "$OUT_DIR/action_ledger_gate.json"
"$PYTHON" -m flightrecorder gate-decision \
  --artifact "$OUT_DIR/action_ledger_gate.json" \
  --expect-recommendation promote_iteration \
  --expect-readiness ready \
  --require-passed \
  --out "$OUT_DIR/promotion_decision.json"
"$PYTHON" -m flightrecorder promotion-ledger \
  --decision-gate "$OUT_DIR/promotion_decision.json" \
  --out "$OUT_DIR/promotion_ledger.json"
"$PYTHON" -m flightrecorder gate-promotion-ledger \
  --promotion-ledger "$OUT_DIR/promotion_ledger.json" \
  --policy examples/promotion_ledger_gate_policy.demo.json \
  --out "$OUT_DIR/promotion_ledger_gate.json"
"$PYTHON" -m flightrecorder promotion-archive \
  --promotion-ledger "$OUT_DIR/promotion_ledger.json" \
  --promotion-ledger-gate "$OUT_DIR/promotion_ledger_gate.json" \
  --decision-gate "$OUT_DIR/promotion_decision.json" \
  --out "$OUT_DIR/promotion_archive" \
  --require-self-contained \
  --force
"$PYTHON" -m flightrecorder gate-export \
  --training-export "$OUT_DIR/training_export" \
  --policy examples/training_gate_policy.demo.json \
  --out "$OUT_DIR/training_gate.json"
# The archive rewrites trainer inputs using their path relative to the preflight.
"$PYTHON" -m flightrecorder trainer-preflight \
  --gate "$OUT_DIR/training_gate.json" \
  --training-export "$OUT_DIR/training_export" \
  --require-gate training_gate \
  --trainer-command "python train.py --dataset training_export" \
  --out "$OUT_DIR/trainer_preflight.json"
"$PYTHON" -m flightrecorder trainer-launch-check \
  --preflight "$OUT_DIR/trainer_preflight.json" \
  --require-gate training_gate \
  --out "$OUT_DIR/trainer_launch_check.json"
"$PYTHON" -m flightrecorder trainer-archive \
  --preflight "$OUT_DIR/trainer_preflight.json" \
  --launch-check "$OUT_DIR/trainer_launch_check.json" \
  --out "$OUT_DIR/trainer_archive" \
  --require-self-contained \
  --force
mkdir -p "$OUT_DIR/trainer_code"
printf "print('trainer placeholder; Flight Recorder never executes this file')\n" > "$OUT_DIR/trainer_code/train.py"
"$PYTHON" -m flightrecorder trainer-archive-check \
  --archive "$OUT_DIR/trainer_archive" \
  --external-code-root "$OUT_DIR/trainer_code" \
  --out "$OUT_DIR/trainer_archive_check.json" \
  --strict
"$PYTHON" -m flightrecorder trainer-consumer-plan \
  --archive-check "$OUT_DIR/trainer_archive_check.json" \
  --out "$OUT_DIR/trainer_consumer_plan.json" \
  --strict
"$PYTHON" scripts/preflight_agentic_training_runtime.py \
  --plan examples/agentic_training/plans/sft_then_dpo_plan.json \
  --skip-default-modules \
  --require-module json \
  --out "$OUT_DIR/agentic_training_runtime_preflight.json"
"$PYTHON" -m flightrecorder agentic-training-flow \
  --plan examples/agentic_training/plans/sft_then_dpo_plan.json \
  --runtime-preflight "$OUT_DIR/agentic_training_runtime_preflight.json" \
  --trainer-consumer-plan "$OUT_DIR/trainer_consumer_plan.json" \
  --out "$OUT_DIR/agentic_training_flow.json"
"$PYTHON" examples/trainer-wrapper/consume_trainer_plan.py \
  --plan "$OUT_DIR/trainer_consumer_plan.json" \
  --out "$OUT_DIR/trainer_wrapper_dry_run.json" \
  --strict
"$PYTHON" -m flightrecorder evidence-bundle \
  --runs "$OUT_DIR" \
  --suite-summary "$OUT_DIR/suite_summary.json" \
  --scenario-quality "$OUT_DIR/scenario_quality.json" \
  --evidence-coverage "$OUT_DIR/evidence_coverage.json" \
  --trace-observability "$OUT_DIR/trace_observability.json" \
  --repair-queue "$OUT_DIR/repair_queue.json" \
  --validation "$OUT_DIR/validation.json" \
  --training-export "$OUT_DIR/training_export" \
  --trainer-preflight "$OUT_DIR/trainer_preflight.json" \
  --trainer-launch-check "$OUT_DIR/trainer_launch_check.json" \
  --trainer-archive "$OUT_DIR/trainer_archive" \
  --trainer-archive-check "$OUT_DIR/trainer_archive_check.json" \
  --trainer-consumer-plan "$OUT_DIR/trainer_consumer_plan.json" \
  --agentic-training-flow "$OUT_DIR/agentic_training_flow.json" \
  --trainer-wrapper-dry-run "$OUT_DIR/trainer_wrapper_dry_run.json" \
  --out "$OUT_DIR/evidence_bundle_trainer.json"
"$PYTHON" -m flightrecorder index --runs "$OUT_DIR" --out "$OUT_DIR/index.html"
printf 'Demo reports written to %s/index.html\n' "$(cd "$OUT_DIR" && pwd)"
