"""Shared warm start, training budgets, checkpoints and held-out evaluation."""
import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import random
import time
import numpy as np
import mujoco
import torch
from torch.nn import functional as F
from .agents import Policy, TDMPC2, Replay
from .env import ACTION_COST, ACTION_DIM, MAX_STEPS, OBS_DIM, REWARD_VERSION, SCENE, BatchTask, scene_hash
from .motion import MotionReference, MOTION_OBS_DIM
from .observations import OBS_VERSION, SensorConfig, load_sensor_config


@dataclass
class Config:
    algorithm: str='ppo'
    backend: str='warp'
    device: str='cuda:0'
    num_envs: int=512
    seed: int=7
    seconds: float=600
    updates: int=0
    rollout: int=32
    epochs: int=4
    batch: int=256
    bc_steps: int=300
    demos: str='outputs/demos/ik.pt'
    output: str=''
    eval_episodes: int=20
    eval_steps: int=MAX_STEPS
    resume: str=''
    sensor_profile: str=''
    ik_planner: bool = False


def read_demos(path,sensor_config=None,*,require_current_reward=False):
    sensor_config=sensor_config or SensorConfig()
    data=torch.load(path,map_location='cpu',weights_only=False)
    if data['scene_hash']!=scene_hash():raise ValueError('Scene changed: regenerate IK demonstrations first')
    if (data['control_dt']!=.04 or data.get('schema_version')!=2
        or data.get('observation_version')!=OBS_VERSION or data.get('sensor_signature')!=sensor_config.signature()):
        raise ValueError('Observation/sensor interface changed: regenerate IK demonstrations')
    if require_current_reward and data.get('reward_version')!=REWARD_VERSION:
        raise ValueError('Reward changed: regenerate IK demonstrations')
    return data


def residual_demonstrations(data, reference, low, high):
    """Label the reference behavior as zero correction and trim terminal tails."""
    rows = []
    indices = []
    for episode in data['episode'].unique():
        ids = (data['episode'] == episode).nonzero().flatten()
        terminals = data['terminated'][ids].nonzero().flatten()
        if len(terminals):
            ids = ids[:int(terminals[0]) + 1]
        rows.append(ids)
        indices.append(torch.arange(len(ids)).clamp_max(len(reference.controls) - 1))
    selected = torch.cat(rows)
    tick = torch.cat(indices)
    length = len(reference.controls)
    def observe(observation, t):
        targets = reference.controls[t, 0].float()
        normalized = ((targets - low) / (high - low) * 2 - 1).clamp(-1, 1)
        return torch.cat((observation, normalized, (t / (length - 1))[:, None]), dim=-1)
    return {**data,
            'observations': observe(data['observations'][selected], tick),
            'next_observations': observe(data['next_observations'][selected], (tick+1).clamp_max(length-1)),
            'actions': torch.zeros(len(selected), ACTION_DIM),
            'rewards': data['rewards'][selected] + ACTION_COST * data['actions'][selected].square().mean(-1),
            'terminated': data['terminated'][selected],
            'ends': data['ends'][selected] | data['terminated'][selected]}


def gae(reward,value,next_value,terminated,ended,gamma=.99,lam=.95):
    # Bootstrap time limits using their actual final observations; stop recursive
    # advantages at every reset so two episodes never leak into one another.
    delta=reward+gamma*(~terminated).float()*next_value-value
    advantage=torch.zeros_like(reward);carry=torch.zeros_like(reward[0])
    for t in reversed(range(len(reward))):
        carry=delta[t]+gamma*lam*(~ended[t]).float()*carry;advantage[t]=carry
    return advantage,advantage+value


def warm_start(agent,data,steps,device):
    model=agent if isinstance(agent,Policy) else agent.model
    opt=torch.optim.Adam(model.parameters(),lr=3e-4)
    obs=data['observations'].to(device);act=data['actions'].to(device)
    for _ in range(steps):
        i=torch.randint(len(obs),(256,),device=device)
        loss=F.mse_loss(agent.mean(obs[i]),act[i])
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
    if isinstance(agent,TDMPC2):agent.target.load_state_dict(agent.model.state_dict())
    return float(loss.detach()) if steps else 0.


def add_demos(replay,data):
    for i in range(len(data['actions'])):
        replay.add(data['observations'][i:i+1].to(replay.device),data['actions'][i:i+1].to(replay.device),
                   data['rewards'][i:i+1].to(replay.device),data['next_observations'][i:i+1].to(replay.device),
                   data['terminated'][i:i+1].to(replay.device),data['ends'][i:i+1].to(replay.device),[-1])
    replay.last.clear()


def ppo_iteration(agent,opt,env,obs,cfg):
    rows=[];completed=[];device=cfg.device
    physics_faults = torch.zeros((), dtype=torch.long, device=device)
    for _ in range(cfg.rollout):
        with torch.no_grad():a,lp,_,value=agent(obs)
        nxt,r,term,trunc,info=env.step(a);end=term|trunc
        physics_faults += info['physics_fault'].sum()
        with torch.no_grad():nv=agent(nxt)[3]
        rows.append((obs,a.detach(),lp.detach(),value.detach(),r,term,end,nv.detach()))
        ids=end.nonzero().flatten()
        if len(ids):
            env.sampler.update(info['stage'][ids],info['success'][ids]);completed.extend(info['success'][ids].float().tolist())
            env.reset(ids);nxt=env.features()[0]
        obs=nxt
    o,a,oldlp,v,r,term,end,nv=[torch.stack(x) for x in zip(*rows)]
    adv,ret=gae(r,v,nv,term,end);o=o.flatten(0,1);a=a.flatten(0,1);oldlp=oldlp.flatten();adv=adv.flatten();ret=ret.flatten()
    adv=(adv-adv.mean())/(adv.std(unbiased=False)+1e-8)
    kl=0.;loss=0.
    for _ in range(cfg.epochs):
        perm=torch.randperm(len(o),device=device)
        for start in range(0,len(o),cfg.batch):
            i=perm[start:start+cfg.batch];_,lp,ent,value=agent(o[i],a[i]);ratio=(lp-oldlp[i]).exp()
            kl=float(((ratio-1)-(lp-oldlp[i])).mean().detach())
            if cfg.ik_planner and kl>.03:break
            pg=-torch.minimum(ratio*adv[i],ratio.clamp(.8,1.2)*adv[i]).mean()
            loss=pg+.5*F.mse_loss(value,ret[i])-.002*ent.mean()
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(agent.parameters(),.5);opt.step()
        if kl>.03:break
    return obs,{'loss':float(loss.detach()) if torch.is_tensor(loss) else loss,'approx_kl':kl,'train_success':float(np.mean(completed)) if completed else None,
                'physics_faults': int(physics_faults)}


def save_checkpoint(path,agent,opt,cfg,env,steps,updates,training_seconds,demo_hash,replay=None):
    payload={'schema_version':2,'observation_version':OBS_VERSION,'sensor_signature':env.sensor_config.signature(),'sensor_config':asdict(env.sensor_config),'algorithm':cfg.algorithm,'config':asdict(cfg),'scene_hash':scene_hash(),
             'demo_hash':demo_hash,'obs_dim':MOTION_OBS_DIM if env.motion else OBS_DIM,'action_dim':ACTION_DIM,'steps':steps,'updates':updates,
             'reward_version':REWARD_VERSION,
             'training_seconds':training_seconds,'agent':agent.state_dict(),
             'optimizer':opt.state_dict() if opt else None,'sampler':env.sampler.state_dict(),
             'torch_rng':torch.get_rng_state(),'numpy_rng':np.random.get_state(),'python_rng':random.getstate(),
             'cuda_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
    if env.motion is not None:
        payload['motion_reference'] = env.motion.reference.checkpoint()
    if replay is not None:
        payload['replay']={k:v for k,v in replay.__dict__.items() if k not in ['last','device']}
    temp=path.with_suffix('.tmp');torch.save(payload,temp);temp.replace(path)


def evaluate(agent,cfg,data,reference=None):
    torch.manual_seed(10007)
    # Evaluate independent full-task episodes together so evaluation does not
    # serialize thousands of tiny GPU steps for every episode.
    if cfg.eval_episodes<1 or cfg.eval_steps<1:raise ValueError('Evaluation episodes and steps must be positive')
    env=BatchTask(cfg.eval_episodes,cfg.backend,cfg.device,seed=10007,demos=data,sensor_config=load_sensor_config(cfg.sensor_profile),reference=reference)
    env.reset(evaluation=True);obs=env.features()[0]
    active=torch.ones(cfg.eval_episodes,dtype=torch.bool,device=cfg.device)
    outcomes=torch.zeros_like(active);returns=torch.zeros(cfg.eval_episodes,device=cfg.device)
    collision_faults=torch.zeros_like(active)
    held_action=torch.zeros(cfg.eval_episodes,6,device=cfg.device)
    if isinstance(agent,TDMPC2):agent.prev=None
    for _ in range(cfg.eval_steps):
        with torch.no_grad():
            if agent is None: a=torch.zeros_like(held_action)
            elif isinstance(agent,Policy): a=agent(obs,deterministic=True)[0]
            else: a=agent.act(obs,deterministic=True)
        a=torch.where(active[:,None],a,held_action)
        obs,r,term,trunc,info=env.step(a);returns+=r*active
        ended=term|trunc
        outcomes|=info['success']&active&ended
        collision_faults |= info['physics_fault'] & active
        active&=~ended;held_action=a
        if not bool(active.any()):break
    return {'episodes':cfg.eval_episodes,'successes':int(outcomes.sum()),'success_rate':float(outcomes.float().mean()),
            'mean_return':float(returns.mean()),'distribution':'full_task_fixed_seed_10007',
            'max_episode_steps':cfg.eval_steps,'physics_fault_episodes':int(collision_faults.sum()),
            'reward_version':REWARD_VERSION}


def train(cfg):
    if cfg.seconds<=0 or cfg.num_envs<1:raise ValueError('seconds and num_envs must be positive')
    if cfg.device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA is unavailable. Use --backend cpu --device cpu --num-envs 2 for a local check.')
    torch.set_num_threads(1);torch.manual_seed(cfg.seed);np.random.seed(cfg.seed);random.seed(cfg.seed)
    setup=time.perf_counter();sensors=load_sensor_config(cfg.sensor_profile)
    data=read_demos(cfg.demos,sensors,require_current_reward=True)
    demo_hash=hashlib.sha256(Path(cfg.demos).read_bytes()).hexdigest()
    out=Path(cfg.output or f'outputs/{cfg.algorithm}/seed_{cfg.seed}');out.mkdir(parents=True,exist_ok=True)
    if cfg.ik_planner and 'reference_ctrl' not in data:
        raise ValueError('IK reference missing. Regenerate the demonstrations with scripts/generate_demos.py')
    reference=MotionReference.from_demos(data,mujoco.MjModel.from_xml_path(str(SCENE))) if cfg.ik_planner else None
    obs_dim=MOTION_OBS_DIM if reference else OBS_DIM
    env=BatchTask(cfg.num_envs,cfg.backend,cfg.device,cfg.seed,data,cfg.algorithm=='ppo_sgs',sensor_config=sensors,reference=reference)
    obs=env.features()[0]
    agent=TDMPC2(cfg.device,obs_dim=obs_dim) if cfg.algorithm=='tdmpc2' else Policy(obs=obs_dim).to(cfg.device)
    opt=None if cfg.algorithm=='tdmpc2' else torch.optim.Adam(agent.parameters(),lr=3e-5 if reference else 3e-4,eps=1e-5)
    replay=Replay(device=cfg.device,obs_dim=obs_dim) if cfg.algorithm=='tdmpc2' else None
    learning_data=residual_demonstrations(data,reference,env.low.cpu(),env.high.cpu()) if reference else data
    steps=updates=0;previous_seconds=0.
    if cfg.resume:
        ck=torch.load(cfg.resume,map_location=cfg.device,weights_only=False)
        if ('motion_reference' in ck) != cfg.ik_planner:raise ValueError('Checkpoint uses a different action interface')
        if ck.get('reward_version')!=REWARD_VERSION:raise ValueError('Checkpoint uses a different reward. Start a fresh training run.')
        if ck.get('observation_version')!=OBS_VERSION or ck.get('sensor_signature')!=load_sensor_config(cfg.sensor_profile).signature():raise ValueError('Old observation interface: retrain from regenerated demonstrations')
        if ck['scene_hash']!=scene_hash() or ck['demo_hash']!=demo_hash or ck['algorithm']!=cfg.algorithm:raise ValueError('Checkpoint task, demonstrations or algorithm differ')
        agent.load_state_dict(ck['agent'])
        if opt:opt.load_state_dict(ck['optimizer'])
        env.sampler.success=ck['sampler']['success'].cpu();env.sampler.count=ck['sampler']['count'].cpu()
        torch.set_rng_state(ck['torch_rng'].cpu());np.random.set_state(ck['numpy_rng']);random.setstate(ck['python_rng'])
        if ck.get('cuda_rng') is not None and torch.cuda.is_available():torch.cuda.set_rng_state_all([r.cpu() for r in ck['cuda_rng']])
        steps=ck['steps'];updates=ck['updates'];previous_seconds=ck['training_seconds']
        if replay and 'replay' in ck:
            replay.__dict__.update(ck['replay']);replay.device=cfg.device;replay.last={}
    elif replay:add_demos(replay,learning_data)
    # First GPU compilation is setup, not hidden inside the measured train budget.
    if cfg.backend=='warp':
        env.step(torch.zeros(cfg.num_envs,6,device=cfg.device))
    env.reset();obs=env.features()[0]
    if cfg.device.startswith("cuda"):torch.cuda.synchronize()
    setup_seconds=time.perf_counter()-setup;start=time.perf_counter()
    if not cfg.resume:
        bc_loss=warm_start(agent,learning_data,cfg.bc_steps,cfg.device)
        if replay:
            for _ in range(cfg.bc_steps):
                if time.perf_counter()-start>=cfg.seconds:break
                b=replay.sample(cfg.batch,agent.horizon)
                if b is not None:agent.update(b)
        print(f'Warm start: {cfg.bc_steps} BC updates, loss={bc_loss:.5f}',flush=True)
    checkpoint=out/'latest.pt';last_save=0.;initial_updates=updates;initial_steps=steps;reset=None
    with (out/'metrics.jsonl').open('a' if cfg.resume else 'w') as log:
        try:
            while time.perf_counter()-start<cfg.seconds and (not cfg.updates or updates-initial_updates<cfg.updates):
                if replay is None:
                    obs,metrics=ppo_iteration(agent,opt,env,obs,cfg);steps+=cfg.rollout*cfg.num_envs
                else:
                    with torch.no_grad():a=agent.act(obs,reset)
                    nxt,r,term,trunc,info=env.step(a);reset=term|trunc
                    replay.add(obs,a,r,nxt,term,reset)
                    ids=reset.nonzero().flatten();metrics={}
                    if len(ids):
                        env.sampler.update(info['stage'][ids],info['success'][ids]);env.reset(ids)
                    obs=env.features()[0];batch=replay.sample(cfg.batch,agent.horizon)
                    if batch is not None:metrics=agent.update(batch)
                    steps+=cfg.num_envs
                updates+=1;elapsed=time.perf_counter()-start
                row={'updates':updates,'steps':steps,'seconds':elapsed,'setup_seconds':setup_seconds,
                     'start_probabilities':env.sampler.probabilities().tolist(),
                     'online_transitions_per_second':(steps-initial_steps)/max(elapsed,1e-9),**metrics}
                log.write(json.dumps(row)+'\n');log.flush()
                if updates%10==0 or updates==1:print(json.dumps(row),flush=True)
                if elapsed-last_save>=30:
                    save_checkpoint(checkpoint,agent,opt,cfg,env,steps,updates,previous_seconds+elapsed,demo_hash,replay);last_save=elapsed
        finally:
            save_checkpoint(checkpoint,agent,opt,cfg,env,steps,updates,previous_seconds+time.perf_counter()-start,demo_hash,replay)
    torch.save({'config':asdict(cfg),'setup_seconds':setup_seconds,'demo_hash':demo_hash},out/'run.pt')
    training_seconds=previous_seconds+time.perf_counter()-start
    evaluation_start=time.perf_counter()
    report=evaluate(agent,cfg,data,reference)
    if reference is not None and cfg.eval_steps >= len(reference.controls):
        report['ik_only_baseline'] = evaluate(None,cfg,data,reference)
    report.update(steps=steps,updates=updates,training_seconds=training_seconds,evaluation_seconds=time.perf_counter()-evaluation_start,setup_seconds=setup_seconds,
                  scene_hash=scene_hash(),demo_hash=demo_hash,algorithm=cfg.algorithm,
                  observation_version=OBS_VERSION,observation_dim=obs_dim,sensor_config=asdict(env.sensor_config),
                  control_mode='ik_residual' if reference else 'joint_targets')
    (out/'evaluation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
    return checkpoint


def main(default='ppo'):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--algorithm',choices=['ppo','ppo_sgs','tdmpc2'],default=default)
    p.add_argument('--backend',choices=['cpu','warp'],default='warp');p.add_argument('--device',default='cuda:0')
    p.add_argument('--num-envs',type=int);p.add_argument('--seed',type=int,default=7);p.add_argument('--seconds',type=float,default=600)
    p.add_argument('--updates',type=int,default=0);p.add_argument('--rollout',type=int,default=32);p.add_argument('--epochs',type=int,default=4)
    p.add_argument('--batch',type=int,default=256);p.add_argument('--bc-steps',type=int,default=300)
    p.add_argument('--sensor-profile',default='');p.add_argument('--demos',default='outputs/demos/ik.pt');p.add_argument('--output',default='');p.add_argument('--resume',default='')
    p.add_argument('--episodes',type=int,default=20);p.add_argument('--eval-steps',type=int,default=MAX_STEPS)
    p.add_argument('--ik-planner',action='store_true');p.add_argument('--evaluate-ik',action='store_true')
    p.add_argument('--evaluate',default='');p.add_argument('--train',action='store_true');p.add_argument('--check-scene',action='store_true')
    a=p.parse_args()
    if a.check_scene:
        e=BatchTask();print(f'Scene OK: observations={e.features()[0].shape[-1]}, actions=6, control_dt=.04');return
    cfg=Config(**{k:v for k,v in vars(a).items() if k in Config.__dataclass_fields__ and k!='num_envs'},
               num_envs=a.num_envs or (16 if a.algorithm=='tdmpc2' else 512),eval_episodes=a.episodes)
    if a.evaluate_ik:
        torch.set_num_threads(1);data=read_demos(cfg.demos,load_sensor_config(cfg.sensor_profile))
        reference=MotionReference.from_demos(data,mujoco.MjModel.from_xml_path(str(SCENE)))
        print(json.dumps(evaluate(None,cfg,data,reference),indent=2))
    elif a.evaluate:
        torch.set_num_threads(1);ck=torch.load(a.evaluate,map_location=a.device,weights_only=False)
        if ck.get('observation_version')!=OBS_VERSION or ck.get('sensor_signature')!=load_sensor_config(cfg.sensor_profile).signature():raise ValueError('Old observation interface: retrain this checkpoint')
        if ck['scene_hash']!=scene_hash():raise ValueError('Checkpoint scene differs')
        reference=MotionReference.from_checkpoint(ck['motion_reference']) if 'motion_reference' in ck else None
        cfg.algorithm=ck['algorithm'];agent=TDMPC2(a.device,obs_dim=ck['obs_dim']) if cfg.algorithm=='tdmpc2' else Policy(obs=ck['obs_dim']).to(a.device)
        agent.load_state_dict(ck['agent']);report=evaluate(agent,cfg,read_demos(a.demos,load_sensor_config(a.sensor_profile)),reference);print(json.dumps(report,indent=2))
    else:train(cfg)
