"""One tensor task definition for native MuJoCo and MuJoCo Warp physics."""
from pathlib import Path
import hashlib
import json
import numpy as np
import mujoco
import torch
from .observations import (OBS_DIM, OBS_VERSION, SensorConfig, RobotKinematics,
                           ObservationBuilder, SimulatedPoseSensor, limit_targets)
from .motion import MotionController

ROOT = Path(__file__).resolve().parents[2]
SCENE = ROOT / 'envs/pen_cap_scene.xml'
JOINTS = ('robot_shoulder_pan', 'robot_shoulder_lift', 'robot_elbow_flex',
          'robot_wrist_flex', 'robot_wrist_roll', 'robot_gripper')
ACTION_DIM, CONTROL_DT, MAX_STEPS = 6, .04, 1800
REWARD_VERSION = 2
ACTION_COST = .001


def task_reward(previous, current, action, success, dropped):
    """Shape progress without rewarding a stalled, unsuccessful trajectory."""
    previous = (previous + 4.).clamp_min(0.)
    current = (current + 4.).clamp_min(0.)
    current = torch.where(success | dropped, 0., current)
    return (.99 * current - previous + 20. * success.float() - 2. * dropped.float()
            - .01 - ACTION_COST * action.square().mean(-1))


def scene_hash():
    paths = [SCENE, *sorted((ROOT/'robots').rglob('*.xml')), *sorted((ROOT/'robots').rglob('*.stl')),
             *sorted((ROOT/'assets').glob('*.stl'))]
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path.relative_to(ROOT)).encode()); digest.update(path.read_bytes())
    # This comment-only XML revision shares the original training scene ID.
    scene_id = digest.hexdigest()
    if scene_id == '74177a44e1481fa90bd98265cbddcae46a7ed9f54d28711ff3ec810311759ce2':
        return 'b3ed8a429195b712e6cad7190a642dac608be7c64a151746be1926185eaa54f5'
    return scene_id


class StartSampler:
    """Success-guided reset sampling; never used for evaluation."""
    def __init__(self, adaptive=False):
        self.adaptive = adaptive
        self.success = torch.tensor([.05, .15, .3, .5, .7])
        self.count = torch.zeros(5, dtype=torch.long)

    def probabilities(self):
        if not self.adaptive:
            return torch.tensor([.5, .125, .125, .125, .125])
        weights = torch.exp(-((self.success-.5)**2)/.08) + .05
        weights = .75 * weights / weights.sum()
        weights[0] += .25
        return weights

    def update(self, stages, outcomes):
        for stage, outcome in zip(stages.detach().cpu().tolist(), outcomes.detach().cpu().tolist()):
            self.success[stage] = .9*self.success[stage] + .1*float(outcome)
            self.count[stage] += 1

    def state_dict(self):
        return {'adaptive': self.adaptive, 'success': self.success, 'count': self.count}


class BatchTask:
    def __init__(self, n=1, backend='cpu', device='cpu', seed=7, demos=None, adaptive=False, sensor_config=None, reference=None):
        self.n, self.backend, self.device = n, backend, torch.device(device)
        if backend == 'warp' and self.device.type != 'cuda':
            raise ValueError('Warp training requires a CUDA device; use --backend cpu for local checks')
        self.model = mujoco.MjModel.from_xml_path(str(SCENE))
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.sampler = StartSampler(adaptive)
        self.demos = demos
        self.sensor_config = sensor_config or SensorConfig()
        self.stage = torch.zeros(n, dtype=torch.long, device=self.device)
        self.elapsed = torch.zeros_like(self.stage); self.hold = torch.zeros_like(self.stage)
        ids = [self.model.joint(j).id for j in JOINTS]
        self.qadr = self.model.jnt_qposadr[ids]; self.vadr = self.model.jnt_dofadr[ids]
        self.aids = [self.model.actuator(j).id for j in JOINTS]
        self.low = self.tensor(self.model.actuator_ctrlrange[self.aids, 0])
        self.high = self.tensor(self.model.actuator_ctrlrange[self.aids, 1])
        self.scales = torch.maximum(self.low.abs(), self.high.abs()).clamp_min(.1)
        self.cap = self.model.body('cap').id; self.marker = self.model.body('marker').id
        self.ee = self.model.site('robot_gripperframe').id
        self.pads = [self.model.geom(p).id for p in ['robot_fixed_finger_pad','robot_moving_finger_pad']]
        self.geom_body = torch.tensor(self.model.geom_bodyid.copy(),device=self.device,dtype=torch.long)
        self.free = [self.model.joint(k+'_free').qposadr[0] for k in ['cap','marker']]
        holder = mujoco.MjData(self.model); mujoco.mj_forward(self.model,holder)
        self.hole = self.tensor(holder.geom('socket_stop').xpos + [0,0,.061])
        self.substeps = round(CONTROL_DT/self.model.opt.timestep)
        if backend == 'warp':
            import warp as wp
            import mujoco_warp as mw
            wp.init()
            self.wp, self.mw = wp, mw
            self.torch_stream = torch.cuda.Stream(device=self.device)
            self.stream = wp.stream_from_torch(self.torch_stream)
            with wp.ScopedDevice(str(self.device)), wp.ScopedStream(self.stream):
                self.wm = mw.put_model(self.model)
                self.wd = mw.put_data(self.model, holder, nworld=n, nconmax=512, njmax=2048)
            torch.cuda.current_stream(self.device).wait_stream(self.torch_stream)
            self.state = {k: wp.to_torch(getattr(self.wd,k)) for k in
                          ['qpos','qvel','ctrl','xpos','xmat','site_xpos','site_xmat','cvel']}
            self._graph = None
        else:
            self.datas = [mujoco.MjData(self.model) for _ in range(n)]
            self.state = {}
        self.kinematics = RobotKinematics(self.model,self.device)
        self.motion = MotionController(n, reference, self.kinematics) if reference is not None else None
        if self.motion is not None and backend == 'warp':
            if self.aids != list(range(self.model.nu)):
                raise ValueError('The IK reference must supply all simulator actuators in model order')
            self.control_sequence = torch.empty((self.substeps, n, self.model.nu), device=self.device)
            self.warp_controls = [wp.from_torch(values) for values in self.control_sequence.unbind()]
        self.observer = ObservationBuilder(n,self.kinematics,self.sensor_config)
        self.sensor = SimulatedPoseSensor(n,self.kinematics,self.generator,self.sensor_config)
        self.commanded = torch.zeros(n,6,device=self.device)
        self.reset(torch.arange(n,device=self.device), evaluation=True)

    def tensor(self,a):
        return torch.as_tensor(np.array(a,copy=True),dtype=torch.float32,device=self.device)

    def refresh(self):
        if self.backend == 'cpu':
            for k in ['qpos','qvel','ctrl','xpos','xmat','site_xpos','site_xmat','cvel']:
                self.state[k] = self.tensor(np.stack([getattr(d,k) for d in self.datas]))
        self.state['xmat'] = self.state['xmat'].reshape(self.n,-1,3,3)
        self.state['site_xmat'] = self.state['site_xmat'].reshape(self.n,-1,3,3)

    def contacts(self):
        # Returns actual contact flags, rather than proximity-based fake grasps.
        flags = torch.zeros((self.n,5),dtype=torch.long,device=self.device)
        if self.backend == 'cpu':
            for i,d in enumerate(self.datas):
                for c in d.contact:
                    if c.dist > .001: continue
                    a,b = int(c.geom1),int(c.geom2)
                    ba,bb = self.model.geom_bodyid[[a,b]]
                    for j,body in enumerate([self.marker,self.cap]):
                        for p,pad in enumerate(self.pads):
                            if (ba==body and b==pad) or (bb==body and a==pad): flags[i,j*2+p]=1
                    if {ba,bb}=={self.marker,self.cap}: flags[i,4]=1
        else:
            wp=self.wp; c=self.wd.contact
            geom=wp.to_torch(c.geom).long(); world=wp.to_torch(c.worldid).long()
            count=wp.to_torch(self.wd.nacon)[0]
            valid=(torch.arange(len(world),device=self.device)<count)&(world>=0)&(world<self.n)&(geom>=0).all(-1)&(wp.to_torch(c.dist)<=.001)
            a,b=geom[:,0].clamp(0,self.model.ngeom-1),geom[:,1].clamp(0,self.model.ngeom-1)
            ba,bb=self.geom_body[a],self.geom_body[b]
            w=world.clamp(0,self.n-1)
            for j,body in enumerate([self.marker,self.cap]):
                for p,pad in enumerate(self.pads):
                    mask=valid&(((ba==body)&(b==pad))|((bb==body)&(a==pad)))
                    flags[:,j*2+p].scatter_add_(0,w,mask.long())
            mask=valid&(((ba==self.marker)&(bb==self.cap))|((bb==self.marker)&(ba==self.cap)))
            flags[:,4].scatter_add_(0,w,mask.long())
        return flags>0

    def features(self):
        s=self.state; cap=s['xpos'][:,self.cap]; marker=s['xpos'][:,self.marker]
        ca=s['xmat'][:,self.cap,:,2]; ma=s['xmat'][:,self.marker,:,2]
        ee=s['site_xpos'][:,self.ee]; contact=self.contacts()
        mg=contact[:,:2].all(-1); cg=contact[:,2:4].all(-1)
        marker_seated=((marker-self.hole).norm(dim=-1)<.009)&(-ma[:,2]>.98)
        rel=cap-marker; depth=(rel*(-ma)).sum(-1)
        lateral=(rel-depth[:,None]*(-ma)).norm(dim=-1)
        seated=marker_seated&(lateral<.008)&((depth-.070).abs()<.012)&((ca*(-ma)).sum(-1)>.95)&contact[:,4]
        # Reward and termination may use privileged simulation state. The
        # actor and critic receive only the separate camera/encoder interface.
        obs=self.observer.output.clone()
        if self.motion is not None:
            obs = self.motion.features(obs)
        # Shared dense reward: marker insertion first, then cap insertion.
        obj=torch.where(marker_seated[:,None],cap,marker)
        goal=torch.where(marker_seated[:,None],marker-.070*ma,self.hole.expand_as(marker))
        grasp=torch.where(marker_seated,cg,mg).float()
        alignment=torch.where(marker_seated,(ca*(-ma)).sum(-1),-ma[:,2])
        potential=-(obj-ee).norm(dim=-1)/.15-(obj-goal).norm(dim=-1)/.12+.25*alignment+.15*grasp
        dropped=(cap[:,2]<.705)|(marker[:,2]<.705)
        return obs,potential,seated&~cg,dropped

    def reset(self,indices=None,evaluation=False):
        if indices is None:indices=torch.arange(self.n,device=self.device)
        if not len(indices):return
        k=len(indices)
        stages=torch.zeros(k,dtype=torch.long,device=self.device) if evaluation else torch.multinomial(
            self.sampler.probabilities().to(self.device),k,replacement=True,generator=self.generator)
        if self.demos is None:
            q=self.tensor(self.model.qpos0).repeat(k,1);v=torch.zeros((k,self.model.nv),device=self.device)
            ctrl=q[:,self.qadr].clone()
        else:
            choices=self.demos['starts'][stages.cpu()].to(self.device)
            q=self.demos['qpos'][choices.cpu()].to(self.device).clone()
            v=self.demos['qvel'][choices.cpu()].to(self.device).clone()
            ctrl=self.demos['ctrl'][choices.cpu()].to(self.device).clone()
        # Independently vary tabletop objects. Later demonstration starts keep
        # their exact contact configurations instead of perturbing held objects.
        for adr in self.free:
            tabletop=stages==0
            jitter=(torch.rand((k,2),generator=self.generator,device=self.device)-.5)*2*self.sensor_config.translation_jitter_m
            q[:,adr:adr+2]+=jitter*tabletop[:,None]
            yaw=(torch.rand(k,generator=self.generator,device=self.device)-.5)*2*self.sensor_config.yaw_jitter_rad*tabletop
            c=torch.cos(yaw/2);sn=torch.sin(yaw/2);w,x,y,z=q[:,adr+3:adr+7].unbind(-1)
            q[:,adr+3:adr+7]=torch.stack([c*w-sn*z,c*x-sn*y,c*y+sn*x,c*z+sn*w],-1)
        if self.backend=='cpu':
            for i,qi,vi,ci in zip(indices.cpu().tolist(),q.cpu().numpy(),v.cpu().numpy(),ctrl.cpu().numpy()):
                d=self.datas[i];mujoco.mj_resetData(self.model,d);d.qpos[:]=qi;d.qvel[:]=vi;d.ctrl[self.aids]=ci;mujoco.mj_forward(self.model,d)
        else:
            self.state['qpos'][indices]=q;self.state['qvel'][indices]=v;self.state['ctrl'][indices[:,None],self.aids]=ctrl
            self.wp.to_torch(self.wd.qacc_warmstart)[indices]=0
            self.wp.to_torch(self.wd.time)[indices]=0
            self.wp.to_torch(self.wd.overflow)[indices] = 0
            self.torch_stream.wait_stream(torch.cuda.current_stream(self.device))
            with self.wp.ScopedDevice(str(self.device)), self.wp.ScopedStream(self.stream):self.mw.forward(self.wm,self.wd)
            torch.cuda.current_stream(self.device).wait_stream(self.torch_stream)
        self.stage[indices]=stages;self.elapsed[indices]=0;self.hold[indices]=0
        self.refresh()
        self.commanded[indices]=ctrl
        self.observer.reset(indices);self.sensor.reset(indices)
        if self.motion is not None:
            self.motion.reset(indices, stages)
        self.observer.previous_action[indices]=(ctrl-self.low)/(self.high-self.low)*2-1
        self.update_observation(indices)

    def update_observation(self,indices=None):
        if indices is None:indices=torch.arange(self.n,device=self.device)
        s=self.state;fk=self.kinematics;k=len(indices)
        q=s['qpos'][indices][:,self.qadr]
        q=q+torch.randn(q.shape,device=self.device,generator=self.generator)*self.sensor_config.encoder_std_rad
        positions=torch.stack([s['xpos'][indices,self.marker],s['xpos'][indices,self.cap],self.hole.expand(k,3)],1)
        axes=torch.stack([s['xmat'][indices,self.marker,:,2],s['xmat'][indices,self.cap,:,2],
                          self.tensor([0,0,1]).expand(k,3)],1)
        positions=fk.to_base(positions);axes=fk.axis_to_base(axes)
        estimates=self.sensor.measure(indices,q,positions,axes)
        observation = self.observer.update(indices,q,*estimates)
        if self.motion is not None:
            self.motion.observe(self.observer, indices)
        return observation

    def step(self,action):
        previous_obs,old,_,_=self.features()
        collision_fault = torch.zeros_like(self.hold, dtype=torch.bool)
        sequence = None
        if self.motion is None:
            target=self.low+(action.clamp(-1,1)+1)*.5*(self.high-self.low)
            ctrl=limit_targets(target,self.commanded,self.low,self.high,feedback=self.observer.q)
            tracking_ok=(self.observer.age[:,:2]<=self.sensor_config.max_age_s).all(-1)
            hold=self.observer.q.clamp(self.low,self.high)
            ctrl=torch.where(tracking_ok[:,None],ctrl,hold)
        else:
            sequence = self.motion.command_sequence(action, self.observer, self.commanded)
            ctrl = sequence[:, -1].float()
        self.commanded=ctrl.clone()
        self.observer.previous_action=(ctrl-self.low)/(self.high-self.low)*2-1
        if self.backend=='cpu' and sequence is not None:
            for data, commands in zip(self.datas, sequence.detach().numpy()):
                for command in commands:
                    data.ctrl[self.aids] = command
                    mujoco.mj_step(self.model, data)
        elif self.backend=='cpu':
            for d,c in zip(self.datas,ctrl.detach().cpu().numpy()):
                d.ctrl[self.aids]=c
                mujoco.mj_step(self.model,d,nstep=self.substeps)
        else:
            if sequence is None:
                self.state['ctrl'][:,self.aids]=ctrl
            else:
                self.control_sequence.copy_(sequence.transpose(0, 1))
            self.torch_stream.wait_stream(torch.cuda.current_stream(self.device))
            with self.wp.ScopedDevice(str(self.device)), self.wp.ScopedStream(self.stream):
                if self._graph is None:
                    # Compile once before capturing the repeated physics workload.
                    self.mw.forward(self.wm,self.wd)
                    with self.wp.ScopedCapture(stream=self.stream) as capture:
                        for substep in range(self.substeps):
                            if self.motion is not None:
                                self.wp.copy(self.wd.ctrl, self.warp_controls[substep])
                            self.mw.step(self.wm,self.wd)
                    self._graph=capture.graph
                self.wp.capture_launch(self._graph)
            torch.cuda.current_stream(self.device).wait_stream(self.torch_stream)
            # Iteration limits report solver convergence, not exhausted storage.
            # MuJoCo also accepts the last iterate when its solver hits the limit.
            solver_limits = self.mw.OverflowType.ITERATIONS | self.mw.OverflowType.LS_ITERATIONS
            # A failed convex penetration solve invalidates that world's
            # transition. End the episode so the trainer can reset it.
            epa_horizon = self.mw.OverflowType.EPA_HORIZON
            flags_by_world = self.wp.to_torch(self.wd.overflow)
            collision_fault = (flags_by_world & int(epa_horizon)) != 0
            overflow = flags_by_world & ~int(solver_limits | epa_horizon)
            if bool(overflow.any()):
                flags = ', '.join(str(self.mw.OverflowType(value).name) for value in overflow.unique().tolist() if value)
                raise RuntimeError(f'Warp physics buffer overflow: {flags}')
        if self.motion is not None:
            self.motion.advance()
        self.refresh();self.update_observation()
        obs,potential,seated,dropped=self.features()
        self.elapsed+=1;self.hold=torch.where(seated,self.hold+1,0)
        success=(self.hold>=5)&~collision_fault;terminated=success|dropped|collision_fault;truncated=self.elapsed>=MAX_STEPS
        reward=task_reward(old,potential,action,success,dropped)
        reward = torch.where(collision_fault, -2., reward)
        obs = torch.where(collision_fault[:, None], previous_obs, obs)
        return obs,reward,terminated,truncated,{'success':success,'stage':self.stage.clone(),'physics_fault':collision_fault}
