#!/usr/bin/env bash

# Safety checks for autonomous investigation
# Ensures sufficient resources and prevents runaway processes

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

# Colors for output
RED='\033[0;31m'
YELLOW='\033[1;33m'
GREEN='\033[0;32m'
NC='\033[0m' # No Color

error() {
    echo -e "${RED}ERROR: $1${NC}" >&2
    return 1
}

warning() {
    echo -e "${YELLOW}WARNING: $1${NC}" >&2
}

success() {
    echo -e "${GREEN}✓ $1${NC}"
}

check_resources() {
    local failed=0

    echo "Running safety checks..."

    # Check disk space (need at least 5GB free)
    local disk_free_gb
    if command -v df &> /dev/null; then
        disk_free_gb=$(df -BG . | tail -1 | awk '{print $4}' | sed 's/G//')
        if [ "$disk_free_gb" -lt 5 ]; then
            error "Insufficient disk space: ${disk_free_gb}GB free (minimum 5GB required)"
            failed=1
        else
            success "Disk space OK (${disk_free_gb}GB free)"
        fi
    else
        warning "Cannot check disk space (df not available)"
    fi

    # Check if we're in the right directory
    if [ ! -f "Cargo.toml" ]; then
        error "Not in project root (Cargo.toml not found)"
        failed=1
    else
        success "Project root verified"
    fi

    # Check for hung processes (too many training processes)
    local training_count
    training_count=$(ps aux | grep -c "ml-prac-01.*train" || true)
    if [ "$training_count" -gt 3 ]; then
        warning "Multiple training processes detected ($training_count), possible hung processes"
        warning "Consider running: pkill -f 'ml-prac-01.*train'"
    else
        success "No hung processes detected"
    fi

    # Check investigation time limit (if investigation is enabled)
    if [ -f ".investigation_enabled" ]; then
        if command -v jq &> /dev/null; then
            local start_time
            start_time=$(jq -r '.start_time // "N/A"' .investigation_enabled)

            if [ "$start_time" != "N/A" ] && [ "$start_time" != "null" ]; then
                local current_time
                current_time=$(date -u +"%Y-%m-%dT%H:%M:%SZ")

                # Calculate elapsed hours (basic calculation)
                local start_epoch
                local current_epoch
                start_epoch=$(date -d "$start_time" +%s 2>/dev/null || echo "0")
                current_epoch=$(date -d "$current_time" +%s 2>/dev/null || echo "0")

                if [ "$start_epoch" -gt 0 ] && [ "$current_epoch" -gt 0 ]; then
                    local elapsed_hours
                    elapsed_hours=$(( (current_epoch - start_epoch) / 3600 ))

                    if [ "$elapsed_hours" -gt 10 ]; then
                        error "Investigation time limit exceeded (${elapsed_hours}h > 10h)"
                        failed=1
                    else
                        success "Investigation time OK (${elapsed_hours}h / 10h)"
                    fi
                fi
            fi
        fi
    fi

    # Check for Python (needed for analysis scripts)
    if ! command -v python3 &> /dev/null; then
        warning "python3 not found, analysis scripts may fail"
    else
        success "python3 available"
    fi

    # Check for jq (needed for JSON processing)
    if ! command -v jq &> /dev/null; then
        warning "jq not found, JSON processing may be limited"
    else
        success "jq available"
    fi

    # Check for cargo (needed for building)
    if ! command -v cargo &> /dev/null; then
        error "cargo not found, cannot build project"
        failed=1
    else
        success "cargo available"
    fi

    # Check if GPU is available (optional, just a warning)
    if command -v nvidia-smi &> /dev/null; then
        if nvidia-smi &>/dev/null; then
            success "GPU detected"
        else
            warning "GPU not accessible, training will be slow"
        fi
    else
        warning "nvidia-smi not found, cannot detect GPU"
    fi

    echo ""
    if [ "$failed" -eq 0 ]; then
        success "All critical safety checks passed"
        return 0
    else
        error "Some safety checks failed"
        return 1
    fi
}

# Run checks if executed directly
if [ "${BASH_SOURCE[0]}" == "${0}" ]; then
    check_resources
fi
