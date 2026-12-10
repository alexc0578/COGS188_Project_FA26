"""Simulation sensor geometry and policy inference for replay."""
import numpy as np
import torch
import mujoco
from .env import SCENE,scene_hash
from .observations import (OBS_VERSION,OBS_DIM,SensorConfig,RobotKinematics,ObservationBuilder,limit_targets)
from .agents import Policy,TDMPC2
from .perception import MarkerlessLocalizer
from .motion import MOTION_OBS_DIM, MotionController, MotionReference



def simulation_calibration():
    model=mujoco.MjModel.from_xml_path(str(SCENE));fk=RobotKinematics(model)
    q=torch.zeros(1,6);ee,er=fk.ee(q);base_ee=np.eye(4);base_ee[:3,:3]=er[0];base_ee[:3,3]=ee[0]
    cameras={}
    optical=np.diag([1.,-1.,-1.])
    for name,(idx,_) in fk.cameras.items():
        p,r=fk.camera(name,q);transform=np.eye(4);transform[:3,:3]=r[0].numpy()@optical;transform[:3,3]=p[0]
        width,height=map(int,model.cam_resolution[idx]);fy=height/(2*np.tan(np.deg2rad(model.cam_fovy[idx]/2)))
        parent='robot_mount' if name=='eagle_eye' else 'gripperframe'
        if parent=='gripperframe':transform=np.linalg.inv(base_ee)@transform
        cameras[name]={'parent_frame':parent,'T_parent_optical':transform.tolist(),
                       'K':[[fy,0,width/2],[0,fy,height/2],[0,0,1]],'distortion':[0.,0.,0.,0.,0.],
                       'resolution':[width,height],'source':0 if name=='eagle_eye' else 1,'latency_s':.04}
    d=mujoco.MjData(model);mujoco.mj_forward(model,d)
    target=fk.to_base(torch.tensor(d.geom('socket_stop').xpos+[0,0,.061],dtype=torch.float32))
    return {'source':'simulation','observation_version':OBS_VERSION,
            'table_z_base_m':0.,'holder_target_base_m':target.tolist(),'holder_axis_base':[0.,0.,1.],'cameras':cameras}


class ReplayPolicy:
    def __init__(self,checkpoint,calibration):
        self.calibration=calibration
        if calibration.get('observation_version')!=OBS_VERSION:raise ValueError('Calibration observation version differs')
        self.model=mujoco.MjModel.from_xml_path(str(SCENE));self.fk=RobotKinematics(self.model)
        self.localizer=MarkerlessLocalizer(calibration)
        saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
        self.motion = None
        obs_dim = OBS_DIM
        if 'motion_reference' in saved:
            self.motion = MotionController(1, MotionReference.from_checkpoint(saved['motion_reference']), self.fk)
            obs_dim = MOTION_OBS_DIM
        if saved.get('observation_version')!=OBS_VERSION or saved.get('obs_dim')!=obs_dim:raise ValueError('Retrain: checkpoint has an incompatible observation interface')
        sensor_config=SensorConfig(**saved.get('sensor_config',{}))
        self.builder=ObservationBuilder(1,self.fk,sensor_config)
        if saved.get('sensor_signature')!=sensor_config.signature() or saved['scene_hash']!=scene_hash():raise ValueError('Checkpoint sensor/robot definition differs')
        self.agent=TDMPC2('cpu',obs_dim=obs_dim) if saved['algorithm']=='tdmpc2' else Policy(obs=obs_dim)
        self.agent.load_state_dict(saved['agent'])
        if isinstance(self.agent,Policy):self.agent.eval()
        else:self.agent.model.eval()
        self.commanded=None;self.last_time=None;self.completion_hold=0;self.complete=False

    def act(self,packet):
        stamp=float(packet['timestamp_s']);q=torch.tensor(packet['joint_positions_rad'],dtype=torch.float32)[None]
        if q.shape!=(1,6) or not torch.isfinite(q).all():raise ValueError('Invalid six-joint encoder packet')
        if bool(((q<self.fk.low-.05)|(q>self.fk.high+.05)).any()):raise ValueError('Encoder mapping is outside model joint limits')
        dt=.04 if self.last_time is None else stamp-self.last_time
        if dt<=0 or dt>.12:raise ValueError('Stale/out-of-order encoder packet; hold the current pose')
        if self.commanded is None:
            self.commanded=q.clone()
            self.builder.previous_action=(q-self.fk.low)/(self.fk.high-self.fk.low)*2-1
            if self.motion is not None:
                self.motion.reset(torch.tensor([0]), torch.tensor([0]))
        if 'pose_estimates' in packet:
            # Replay and external markerless pose providers use this same codec.
            values=packet['pose_estimates'];positions=[];axes=[];valid=[];confidence=[];age=[]
            for name in ['marker','cap','holder']:
                v=values.get(name,{})
                positions.append(v.get('position_base_m',[0,0,0]));axes.append(v.get('axis_base',[0,0,1]))
                valid.append(bool(v.get('valid',False)));confidence.append(float(v.get('confidence',0)));age.append(float(v.get('age_s',1e3)))
            estimates=(positions,axes,valid,confidence,age)
        else:
            predicted=self.builder.pos[0].clone();axes=self.builder.axis[0].clone()
            held=int(self.builder.held[0])
            if held>=0:
                ee,r=self.fk.ee(q);delta=r[0]@self.builder.previous_R[0].T
                predicted[held]=ee[0]+delta@(predicted[held]-self.builder.previous_ee[0]);axes[held]=delta@axes[held]
            estimates=self.localizer.estimate(packet['camera_frames'],self.fk,predicted.numpy(),axes.numpy(),self.builder.age[0].numpy(),held)
        types=[torch.float32,torch.float32,torch.bool,torch.float32,torch.float32]
        args=[torch.as_tensor(np.asarray(v),dtype=d)[None] for v,d in zip(estimates,types)]
        obs=self.builder.update(torch.tensor([0]),q,*args,dt=dt)
        if self.motion is not None:
            self.motion.observe(self.builder, torch.tensor([0]))
            obs = self.motion.features(obs)
        self.last_time=stamp
        tracking_ok=bool((self.builder.age[0,:2]<=self.builder.config.max_age_s).all())
        marker,cap,holder=self.builder.pos[0]
        marker_axis,cap_axis,_=self.builder.axis[0]
        fresh=bool((self.builder.age[0,:2]<.16).all() and (self.builder.confidence[0,:2]>.4).all())
        fitted=fresh and float((marker-holder).norm())<.01 and float(marker_axis[2])<-.98 and float((cap_axis*(-marker_axis)).sum())>.95 and float((cap-(marker-.070*marker_axis)).norm())<.006 and float(q[0,-1])>.12
        self.completion_hold=self.completion_hold+1 if fitted else 0
        self.complete=self.complete or self.completion_hold>=10
        if tracking_ok and not self.complete:
            with torch.no_grad():action=self.agent(obs,deterministic=True)[0] if isinstance(self.agent,Policy) else self.agent.act(obs,deterministic=True)
            if self.motion is None:
                requested=self.fk.low+(action+1)*.5*(self.fk.high-self.fk.low)
                self.commanded=limit_targets(requested,self.commanded,self.fk.low,self.fk.high,dt,feedback=q)
            else:
                commands=self.motion.command_sequence(action,self.builder,self.commanded,dt)
                self.commanded=commands[:, -1].float()
                self.motion.advance()
        else:
            action = torch.zeros_like(q)
            self.commanded=q.clamp(self.fk.low,self.fk.high)
        self.builder.previous_action=(self.commanded-self.fk.low)/(self.fk.high-self.fk.low)*2-1
        return {'joint_targets_rad':self.commanded[0].tolist(),'tracking_ok':tracking_ok,
                'observation':obs[0].tolist(),'timestamp_s':stamp,'task_complete_estimated':self.complete,
                'policy_action': action[0].tolist()}
