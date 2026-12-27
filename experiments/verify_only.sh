# Shared helpers for experiment command generators.

should_submit() {
    "$@" --verify_only >&2
    local status=$?
    case "$status" in
        0)  # Complete: do not submit.
            return 1
            ;;
        1)  # Incomplete: submit the real command.
            return 0
            ;;
        *)
            echo "Verification failed with exit code $status: $*" >&2
            return "$status"
            ;;
    esac
}

# Usage: emit_if_incomplete VERIFY_COMMAND... -- RUN_COMMAND...
# Verification output goes to stderr; only RUN_COMMAND is written to stdout.
emit_if_incomplete() {
    local -a verify_command=()
    while (( $# > 0 )) && [[ "$1" != "--" ]]; do
        verify_command+=("$1")
        shift
    done
    if (( $# == 0 )); then
        echo "emit_if_incomplete requires -- followed by the run command" >&2
        return 2
    fi
    shift

    if should_submit "${verify_command[@]}"; then
        printf '%q ' "$@"
        printf '\n'
    else
        local status=$?
        if (( status > 1 )); then
            return "$status"
        fi
    fi
}
