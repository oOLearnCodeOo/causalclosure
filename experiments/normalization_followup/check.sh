#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ $# -gt 0 ]]; then run_dir="$1"; else run_dir="$(cat "$ROOT/results/normalization_followup_latest.txt")"; fi
"${PYTHON_BIN:-python}" - "$run_dir" "$ROOT" <<'PY'
import json,pathlib,sys,socket
p=pathlib.Path(sys.argv[1]).resolve();root=pathlib.Path(sys.argv[2]).resolve()
if not p.is_relative_to(root/'results'):raise SystemExit('结果目录必须在 CausalClosure/results 中')
print('结果目录：',p)
f=p/'STATUS.json'
s=json.loads(f.read_text()) if f.exists() else {'status':'STARTING_OR_FAILED_BEFORE_INITIALIZATION'}
print(json.dumps(s,ensure_ascii=False,indent=2))
if (p/'DONE').exists() and s.get('status') in ('COMPLETE','COMPLETE_WITH_FAILURES') and (p/'send_to_assistant.tar.gz').is_file():
    print('\n已结束。请发给助手：',p/'send_to_assistant.tar.gz')
    if s['status']=='COMPLETE_WITH_FAILURES':print('有验证候选失败，已保存在 failures.json；请保留该文件一起分析。')
else:
    host=(p/'HOST').read_text().strip() if (p/'HOST').exists() else None
    pid=(p/'PID').read_text().strip() if (p/'PID').exists() else str(s.get('pid',''))
    if host==socket.gethostname() and pid.isdigit():
        proc=pathlib.Path('/proc')/pid/'cmdline'
        try:alive=str(p).encode() in proc.read_bytes()
        except (FileNotFoundError,PermissionError):alive=False
        print('本节点实验进程：','仍在运行' if alive else '未找到匹配进程；尚无成功完成标记')
    else:print('当前主机不能核实启动节点的进程；请结合状态和运行日志检查。')
    print('日志命令：tail -n 80 "'+str(p/'run.log')+'"')
    print('失败或中断时，请发送 STATUS.json 和日志末尾 80 行。RUNNING 状态本身不代表进程仍存活。')
PY
