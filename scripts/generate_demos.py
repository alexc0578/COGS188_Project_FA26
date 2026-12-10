"""Record the contact-driven IK sequence at the shared policy frequency."""
import argparse
import contextlib
import io
from pathlib import Path
import sys
import mujoco
import numpy as np
import torch
torch.set_num_threads(1)

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from manipulation.env import BatchTask, REWARD_VERSION, scene_hash, task_reward
from manipulation.observations import OBS_VERSION, SensorConfig, load_sensor_config
from dataclasses import asdict
from ik_task import PickAndPlace


def generate(output, episodes=3, sensor_profile=''):
    sensors=load_sensor_config(sensor_profile)
    observations=[];actions=[];next_obs=[];rewards=[];terminals=[];ends=[]
    qpos=[];qvel=[];ctrl=[];starts=[];episode_ids=[]
    reference_ctrl=[]
    for episode in range(episodes):
        task=PickAndPlace();env=BatchTask(sensor_config=sensors);env.datas=[task.data]
        # Slight deterministic variations keep the same physical task and layout.
        if episode:
            rng=np.random.default_rng(episode)
            for adr in env.free:task.data.qpos[adr:adr+2]+=rng.uniform(-.0005,.0005,2)
            mujoco.mj_forward(task.model,task.data)
        original_step=mujoco.mj_step;original_move=task.move
        ticks=0;pending=None;boundaries={};hold=0
        base=len(actions)
        def move(name,*args,**kwargs):
            boundaries.setdefault(name, len(actions))
            original_move(name,*args,**kwargs)
        def step(model,data,*args,**kwargs):
            nonlocal ticks,pending,hold
            if data is not task.data:return original_step(model,data,*args,**kwargs)
            if ticks%env.substeps==0:
                env.refresh()
                if ticks==0:
                    ids=torch.tensor([0]);env.observer.reset(ids);env.sensor.reset(ids)
                    env.commanded[0]=torch.tensor(data.ctrl[env.aids],dtype=torch.float32)
                    env.observer.previous_action[0]=(env.commanded[0]-env.low)/(env.high-env.low)*2-1
                    env.update_observation()
                obs,potential,_,_=env.features()
                a=(torch.tensor(data.ctrl[env.aids],dtype=torch.float32)-env.low)/(env.high-env.low)*2-1
                pending=(obs[0].clone(),a.clone(),potential[0].clone(),
                         torch.tensor(data.qpos.copy(),dtype=torch.float32),
                         torch.tensor(data.qvel.copy(),dtype=torch.float32),
                         torch.tensor(data.ctrl[env.aids].copy(),dtype=torch.float32))
            if episode == 0:
                reference_ctrl.append(data.ctrl[env.aids].copy())
            result=original_step(model,data,*args,**kwargs);ticks+=1
            if ticks%env.substeps==0:
                env.refresh()
                env.observer.previous_action[0]=(torch.tensor(data.ctrl[env.aids],dtype=torch.float32)-env.low)/(env.high-env.low)*2-1
                env.update_observation()
                obs,potential,seated,dropped=env.features();hold=hold+1 if seated[0] else 0
                success=torch.tensor(hold>=5)
                o,a,p,qp,qv,ct=pending
                qpos.append(qp);qvel.append(qv);ctrl.append(ct)
                observations.append(o);actions.append(a);next_obs.append(obs[0].clone())
                rewards.append(float(task_reward(p,potential[0],a,success,dropped[0])))
                terminals.append(bool(success or dropped[0]));ends.append(False);episode_ids.append(episode)
            return result
        task.move=move
        mujoco.mj_step=step
        try:
            with contextlib.redirect_stdout(io.StringIO()):task.run()
        finally:mujoco.mj_step=original_step
        ends[-1]=True
        if episode==0:
            starts=[base,boundaries['turn up'],boundaries['clear marker'],boundaries['cap turn'],boundaries['cap align']]
            reference_steps = len(actions)
            anchor_weights = torch.zeros(reference_steps, 3)
            anchor_weights[:boundaries['turn up'], 0] = 1
            turn = slice(boundaries['turn up'],boundaries['transfer'])
            anchor_weights[turn,0] = torch.linspace(1,0,len(anchor_weights[turn]))
            transfer = slice(boundaries['transfer'],boundaries['align'])
            anchor_weights[transfer,2] = torch.linspace(0,1,len(anchor_weights[transfer]))
            anchor_weights[boundaries['align']:boundaries['cap approach'],2] = 1
            approach = slice(boundaries['cap approach'],boundaries['cap descend'])
            fade = torch.linspace(0,1,len(anchor_weights[approach]))
            anchor_weights[approach,1] = fade
            anchor_weights[approach,2] = 1-fade
            anchor_weights[boundaries['cap descend']:boundaries['cap turn'],1] = 1
            cap_turn = slice(boundaries['cap turn'],boundaries['cap transfer'])
            anchor_weights[cap_turn,1] = torch.linspace(1,0,len(anchor_weights[cap_turn]))
            cap_transfer = slice(boundaries['cap transfer'],boundaries['cap align'])
            anchor_weights[cap_transfer,2] = torch.linspace(0,1,len(anchor_weights[cap_transfer]))
            anchor_weights[boundaries['cap align']:,2] = 1
            # Anchor pickup offsets to the initial body positions and the
            # calibrated holder target in the robot base frame.
            initial = mujoco.MjData(env.model)
            initial.qpos[:] = qpos[0]
            mujoco.mj_forward(env.model, initial)
            positions = torch.stack((env.tensor(initial.xpos[env.marker]),
                                     env.tensor(initial.xpos[env.cap]), env.hole))
            reference_positions = env.kinematics.to_base(positions)
            reference_freeze = torch.tensor([boundaries['grip'], boundaries['cap grip']])
        print(f'IK demonstration {episode+1}/{episodes}: {len(actions)-base} transitions, physically seated')
    # Discard an unfinished trailing interval from the recorded reset-state bank.
    total=len(actions)
    payload={'observations':torch.stack(observations),'actions':torch.stack(actions),
             'next_observations':torch.stack(next_obs),'rewards':torch.tensor(rewards),
             'terminated':torch.tensor(terminals),'ends':torch.tensor(ends),'episode':torch.tensor(episode_ids),
             'qpos':torch.stack(qpos[:total]),'qvel':torch.stack(qvel[:total]),'ctrl':torch.stack(ctrl[:total]),
             'starts':torch.tensor(starts),'scene_hash':scene_hash(),'control_dt':.04,'schema_version':2,
             'reward_version':REWARD_VERSION,'observation_version':OBS_VERSION,
             'sensor_signature':sensors.signature(),'sensor_config':asdict(sensors)}
    payload.update(reference_ctrl=torch.from_numpy(np.asarray(reference_ctrl[:reference_steps*env.substeps]))
                   .reshape(reference_steps,env.substeps,6), reference_anchors=anchor_weights,
                   reference_positions=reference_positions, reference_freeze=reference_freeze)
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True);torch.save(payload,output)
    print(output)
    return payload

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',default='outputs/demos/ik.pt');p.add_argument('--episodes',type=int,default=3);p.add_argument('--sensor-profile',default='')
    a=p.parse_args();generate(a.output,a.episodes,a.sensor_profile)
