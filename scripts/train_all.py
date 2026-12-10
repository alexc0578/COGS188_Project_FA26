"""Run the three algorithms locally or on independent Antioch GPU sessions.

Cloud authentication is read from ANTIOCH_TOKEN, or the existing Antioch login.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
ALGORITHMS=['ppo','ppo_sgs','tdmpc2']
CLI=[str(ROOT/'.venv/bin/antioch')]


def run(args,capture=False):
    result=subprocess.run(args,cwd=ROOT,text=True,stdout=subprocess.PIPE if capture else None)
    if result.returncode:
        if capture:print(result.stdout[-4000:],file=sys.stderr)
        raise RuntimeError(f'Command failed ({result.returncode}): {args[0]} {args[1:3]}')
    return result.stdout if capture else ''


def command(algorithm,args,output,remote=False,preflight=False):
    cmd=(['env','MUJOCO_GL=disable','python'] if remote else [sys.executable])+[f'src/{algorithm}.py',
         '--seconds',str(30 if preflight else args.seconds),'--seed',str(args.seed),'--output',str(output)]
    if args.sensor_profile:cmd+=['--sensor-profile','outputs/demos/sensor_profile.json' if remote else args.sensor_profile]
    if args.resume and not preflight:
        cmd += ['--resume', 'outputs/demos/resume.pt' if remote else str(args.resume)]
    if args.ik_planner:
        cmd.append('--ik-planner')
    if args.smoke or preflight:
        cmd+=['--num-envs','2','--updates','1','--rollout','8','--epochs','1','--bc-steps','3',
              '--batch','16','--episodes','1','--eval-steps','8']
    else:cmd+=['--episodes',str(args.episodes)]
    if not remote:cmd+=['--backend',args.backend,'--device',args.device]
    return cmd


def cloud(algorithm,args,run_dir):
    local=run_dir/algorithm;local.mkdir(parents=True,exist_ok=True)
    sid=None;downloaded=False;finished=False
    try:
        print(f"{algorithm}: building image and requesting a GPU session…",flush=True)
        created=json.loads(run(CLI+['session','new','--idle','sim','--idle-timeout','30m','--verbose','--json'],True))
        sid=created.get('session_id') or created.get('session',{}).get('session_id')
        if not sid:raise RuntimeError('Session created but response has no session_id; inspect Antioch console')
        (local/'session.json').write_text(json.dumps({'session_id':sid,'algorithm':algorithm},indent=2)+'\n')
        print(f'{algorithm}: session {sid}',flush=True)
        run(CLI+['service','exec','--session',sid,'--no-stream','--','mkdir','-p','/workspace/project/outputs/demos'])
        run(CLI+['service','cp','--session',sid,str(ROOT/'outputs/demos/ik.pt'),'sim:/workspace/project/outputs/demos/ik.pt'])
        if args.sensor_profile:run(CLI+['service','cp','--session',sid,str(Path(args.sensor_profile).resolve()),'sim:/workspace/project/outputs/demos/sensor_profile.json'])
        if args.resume:
            run(CLI + ['service', 'cp', '--session', sid, str(args.resume.resolve()),
                       'sim:/workspace/project/outputs/demos/resume.pt'])
        if args.preflight and not args.smoke:
            run(CLI + ['service', 'exec', '--session', sid, '--no-stream', '--timeout', '900s', '--',
                       *command(algorithm, args, f'outputs/checks/{algorithm}', remote=True, preflight=True)])
            print(f'{algorithm}: GPU preflight passed', flush=True)
        remote=f'outputs/{algorithm}/seed_{args.seed}'
        run(CLI+['service','exec','--session',sid,'--no-stream','--timeout',f'{int(args.seconds)+900}s','--',*command(algorithm,args,remote,True)])
        finished=True
    finally:
        if sid:
            # Download even after training fails: partial checkpoints and logs
            # are more useful than losing the ephemeral container filesystem.
            try:
                run(CLI+['service','cp','--session',sid,f'sim:/workspace/project/outputs/{algorithm}',str(local)])
                downloaded=True
            except Exception as error:
                print(f'{algorithm}: download failed; keeping session {sid} for recovery: {error}',file=sys.stderr)
            if downloaded:run(CLI+['session','release',sid])
    if not finished:raise RuntimeError(f'{algorithm}: training did not finish')
    if not downloaded:raise RuntimeError(f'{algorithm}: training finished but results still need recovery from {sid}')
    return algorithm


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sensor-profile',default='');p.add_argument('--cloud',action='store_true');p.add_argument('--smoke',action='store_true')
    p.add_argument('--seconds',type=float,default=600);p.add_argument('--seed',type=int,default=7)
    p.add_argument('--episodes',type=int,default=20);p.add_argument('--parallel',type=int,default=3)
    p.add_argument('--algorithm',choices=ALGORITHMS,action='append')
    p.add_argument('--resume', type=Path, help='Resume one algorithm for the additional --seconds budget')
    p.add_argument('--ik-planner', action='store_true', help='Train bounded joint corrections around the shared IK reference')
    p.add_argument('--preflight', action='store_true', help='Check each GPU session before its main training run')
    p.add_argument('--backend',choices=['cpu','warp'],default='cpu');p.add_argument('--device',default='cpu')
    p.add_argument('--dry-run',action='store_true')
    args=p.parse_args()
    if not 1<=args.parallel<=3 or args.seconds<=0:p.error('parallel must be 1–3 and seconds must be positive')
    if args.preflight and not args.cloud:p.error('--preflight requires --cloud')
    algorithms=args.algorithm or ALGORITHMS
    if args.resume and (len(algorithms) != 1 or not args.resume.is_file()):
        p.error('--resume requires an existing checkpoint and exactly one --algorithm')
    if args.dry_run:
        for algorithm in algorithms:print(' '.join(command(algorithm,args,f'outputs/{algorithm}/seed_{args.seed}',args.cloud)))
        return
    sys.path.insert(0,str(ROOT/'src'))
    from manipulation.train import read_demos
    from manipulation.observations import load_sensor_config
    try:
        demos = read_demos(ROOT/'outputs/demos/ik.pt', load_sensor_config(args.sensor_profile), require_current_reward=True)
        if args.ik_planner and 'reference_ctrl' not in demos:
            raise ValueError('The demonstrations need a full-rate motion recording')
    except (FileNotFoundError,ValueError):run([sys.executable,'scripts/generate_demos.py']+(['--sensor-profile',args.sensor_profile] if args.sensor_profile else []))
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    run_dir=ROOT/'outputs'/('antioch' if args.cloud else 'local')/stamp
    run_dir.mkdir(parents=True)
    if args.cloud:
        with ThreadPoolExecutor(max_workers=args.parallel) as pool:
            futures={pool.submit(cloud,algorithm,args,run_dir):algorithm for algorithm in algorithms}
            failures=[]
            for future in as_completed(futures):
                try:print(f'Finished: {future.result()}',flush=True)
                except Exception as error:failures.append(f'{futures[future]}: {error}')
            if failures:raise RuntimeError('\n'.join(failures))
    else:
        for algorithm in algorithms:run(command(algorithm,args,run_dir/algorithm))
    summary=[]
    for path in run_dir.rglob('evaluation.json'):summary.append(json.loads(path.read_text()))
    (run_dir/'comparison.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(f'Results: {run_dir}')

if __name__=='__main__':main()
