#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ $# -gt 0 ]]; then run_dir="$1"; else run_dir="$(cat "$ROOT/results/normalization_followup_latest.txt")"; fi
"${PYTHON_BIN:-python}" - "$run_dir" "$ROOT" <<'PY'
import json,pathlib,sys,socket
p=pathlib.Path(sys.argv[1]).resolve();root=pathlib.Path(sys.argv[2]).resolve()
if not p.is_relative_to(root/'results'):raise SystemExit('Result directory must be inside CausalClosure/results')
print('Result directory:',p)
f=p/'STATUS.json'
s=json.loads(f.read_text()) if f.exists() else {'status':'STARTING_OR_FAILED_BEFORE_INITIALIZATION'}
print(json.dumps(s,ensure_ascii=False,indent=2))
if (p/'DONE').exists() and s.get('status') in ('COMPLETE','COMPLETE_WITH_FAILURES') and (p/'send_to_assistant.tar.gz').is_file():
    print('\nFinished. Please send to the assistant:',p/'send_to_assistant.tar.gz')
    if s['status']=='COMPLETE_WITH_FAILURES':print('Some validation candidates failed; this has been saved in failures.json. Please keep that file and analyze it together with the rest.')
else:
    host=(p/'HOST').read_text().strip() if (p/'HOST').exists() else None
    pid=(p/'PID').read_text().strip() if (p/'PID').exists() else str(s.get('pid',''))
    if host==socket.gethostname() and pid.isdigit():
        proc=pathlib.Path('/proc')/pid/'cmdline'
        try:alive=str(p).encode() in proc.read_bytes()
        except (FileNotFoundError,PermissionError):alive=False
        print('Experiment process on this node:','still running' if alive else 'no matching process found; no success completion marker yet')
    else:print('The current host cannot verify the process on the launching node; please check using the status and run log together.')
    print('Log command: tail -n 80 "'+str(p/'run.log')+'"')
    print('On failure or interruption, please send STATUS.json and the last 80 lines of the log. A RUNNING status by itself does not mean the process is still alive.')
PY
