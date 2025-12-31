#!/usr/bin/env bash

# Control interface for autonomous investigation
# Commands: enable, disable, status, resume

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

STATE_FILE=".investigation_enabled"

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

info() {
    echo -e "${GREEN}$1${NC}"
}

warn() {
    echo -e "${YELLOW}$1${NC}"
}

error() {
    echo -e "${RED}$1${NC}" >&2
}

cmd_enable() {
    if [ -f "$STATE_FILE" ]; then
        local enabled
        enabled=$(jq -r '.enabled // false' "$STATE_FILE")
        if [ "$enabled" == "true" ]; then
            warn "Investigation already enabled"
            return 0
        fi
    fi

    # Create state file
    cat > "$STATE_FILE" <<EOF
{
  "enabled": true,
  "mode": "autonomous",
  "max_cycles": 20,
  "current_phase": "quick_wins",
  "cycles_completed": 0,
  "start_time": "$(date -u +"%Y-%m-%dT%H:%M:%SZ")",
  "best_ratio": 999.0
}
EOF

    info "Investigation mode ENABLED"
    info "Max cycles: 20"
    info "Time limit: 10 hours"
    info ""
    info "The autonomous agent will run after each commit"
    info "To trigger manually: ./scripts/autonomous_agent.sh"
    info "To disable: ./scripts/agent_control.sh disable"
}

cmd_disable() {
    if [ ! -f "$STATE_FILE" ]; then
        warn "Investigation not enabled"
        return 0
    fi

    # Update state to disabled
    local tmp_file
    tmp_file=$(mktemp)
    jq '.enabled = false' "$STATE_FILE" > "$tmp_file" && mv "$tmp_file" "$STATE_FILE"

    info "Investigation mode DISABLED"
    info "Autonomous cycles will no longer run"
    info ""
    info "State preserved in $STATE_FILE"
    info "To re-enable: ./scripts/agent_control.sh enable"
}

cmd_status() {
    if [ ! -f "$STATE_FILE" ]; then
        warn "Investigation not configured"
        echo ""
        echo "Run: ./scripts/agent_control.sh enable"
        return 0
    fi

    echo "Investigation Status:"
    echo "===================="
    echo ""

    local enabled
    local cycles
    local phase
    local start_time
    local best_ratio

    enabled=$(jq -r '.enabled // false' "$STATE_FILE")
    cycles=$(jq -r '.cycles_completed // 0' "$STATE_FILE")
    phase=$(jq -r '.current_phase // "unknown"' "$STATE_FILE")
    start_time=$(jq -r '.start_time // "N/A"' "$STATE_FILE")
    best_ratio=$(jq -r '.best_ratio // 999.0' "$STATE_FILE")

    if [ "$enabled" == "true" ]; then
        info "Status: ENABLED"
    else
        warn "Status: DISABLED"
    fi

    echo "Cycles completed: $cycles / 20"
    echo "Current phase: $phase"
    echo "Start time: $start_time"

    if [ "$best_ratio" != "999.0" ]; then
        echo "Best ratio: $best_ratio"

        # Check if goal achieved
        if (( $(echo "$best_ratio <= 1.10" | bc -l) )); then
            info "Goal ACHIEVED (ratio ≤ 1.10)"
        else
            local gap_percent
            gap_percent=$(echo "scale=1; ($best_ratio - 1.0) * 100" | bc)
            echo "Gap to goal: ${gap_percent}%"
        fi
    fi

    echo ""

    # Show latest cycles if log exists
    if [ -f "results/investigation_log.jsonl" ]; then
        echo "Recent cycles:"
        echo "--------------"
        tail -5 results/investigation_log.jsonl | while read -r line; do
            local cycle_num
            local ratio
            local success
            cycle_num=$(echo "$line" | jq -r '.cycle // "?"')
            ratio=$(echo "$line" | jq -r '.performance_ratio // "?"')
            success=$(echo "$line" | jq -r '.success // false')

            if [ "$success" == "true" ]; then
                info "  Cycle $cycle_num: ratio=$ratio SUCCESS"
            else
                echo "  Cycle $cycle_num: ratio=$ratio"
            fi
        done
    fi

    echo ""

    # Check for running processes
    local running
    running=$(ps aux | grep -c "autonomous_agent.sh" || true)
    if [ "$running" -gt 1 ]; then  # > 1 because grep matches itself
        info "Autonomous agent is RUNNING"
    else
        echo "No active investigation process"
    fi
}

cmd_resume() {
    local cycle="${1:-}"

    if [ -z "$cycle" ]; then
        error "Usage: $0 resume --cycle N"
        return 1
    fi

    if [ ! -f "$STATE_FILE" ]; then
        error "Investigation not initialized"
        return 1
    fi

    # Update cycles_completed to resume from specified cycle
    local tmp_file
    tmp_file=$(mktemp)
    jq ".cycles_completed = $cycle | .enabled = true" "$STATE_FILE" > "$tmp_file" && mv "$tmp_file" "$STATE_FILE"

    info "Investigation resumed from cycle $cycle"
    info "Run: ./scripts/autonomous_agent.sh"
}

cmd_reset() {
    if [ -f "$STATE_FILE" ]; then
        rm "$STATE_FILE"
        info "Investigation state reset"
    fi

    if [ -d "results" ]; then
        warn "Results directory exists. Archive it manually if needed:"
        echo "  mv results results_backup_$(date +%Y%m%d_%H%M%S)"
    fi
}

# Main command dispatcher
case "${1:-}" in
    enable)
        cmd_enable
        ;;
    disable)
        cmd_disable
        ;;
    status)
        cmd_status
        ;;
    resume)
        shift
        if [ "${1:-}" == "--cycle" ]; then
            cmd_resume "${2:-}"
        else
            error "Usage: $0 resume --cycle N"
            exit 1
        fi
        ;;
    reset)
        cmd_reset
        ;;
    *)
        echo "Autonomous Investigation Control"
        echo "================================"
        echo ""
        echo "Usage: $0 {enable|disable|status|resume|reset}"
        echo ""
        echo "Commands:"
        echo "  enable          Enable autonomous investigation"
        echo "  disable         Disable autonomous investigation"
        echo "  status          Show current investigation status"
        echo "  resume --cycle N  Resume from specific cycle"
        echo "  reset           Reset investigation state"
        echo ""
        exit 1
        ;;
esac
