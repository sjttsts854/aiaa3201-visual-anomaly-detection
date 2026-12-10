"""Sequential experiments with persistent logs and verifiable child process IDs."""
import argparse
import os
import subprocess
import sys
import time
from protocol import ROOT,write_json

METHODS=('template','anomalydino','random_memory','coverage_memory','balanced_memory')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',choices=('pilot','full'),default='pilot')
    parser.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS))
    args=parser.parse_args()
    logdir=ROOT/'outputs/logs'
    logdir.mkdir(parents=True,exist_ok=True)
    state={'stage':args.stage,'supervisor_pid':os.getpid(),'status':'running','completed_methods':[]}
    for method in args.methods:
        command=[sys.executable,'-u','run_experiment.py','--method',method]
        if args.stage=='full':
            command+=['--shots','1','2','4','8','--seeds','0','1','2']
        else:
            command+=['--shots','1','--seeds','0']
        logpath=logdir/f'{args.stage}_{method}_{time.time_ns()}.log'
        print(f'Starting {args.stage}: {method}; log {logpath.name}',flush=True)
        with logpath.open('w',encoding='utf-8') as log:
            process=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            state.update({'active_method':method,'child_pid':process.pid,'log_path':str(logpath)})
            write_json(ROOT/'outputs/suite_state.json',state)
            code=process.wait()
        if code:
            state.update({'status':'failed','exit_code':code})
            write_json(ROOT/'outputs/suite_state.json',state)
            print(logpath.read_text(encoding='utf-8',errors='replace')[-6000:],flush=True)
            raise SystemExit(code)
        state['completed_methods'].append(method)
        print(f'Completed {method}',flush=True)
        subprocess.run([sys.executable,'summarize.py'],cwd=ROOT,stdout=subprocess.DEVNULL,check=True)
    state.update({'status':'complete','child_pid':None,'active_method':None})
    write_json(ROOT/'outputs/suite_state.json',state)
    print(f'{args.stage} suite complete',flush=True)


if __name__=='__main__':
    main()
