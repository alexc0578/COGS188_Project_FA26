"""State observations for simulated manipulation.

Coordinates are metres in robot_mount coordinates; axes are directed unit
vectors (marker toward butt, cap toward closed end). No contact flags, task
phase labels, or simulator object velocities enter this observation.
"""
from dataclasses import asdict, dataclass
import hashlib
import json
import numpy as np
import mujoco
import torch
from torch.nn import functional as F

OBS_DIM = 42
OBS_VERSION = 2
OBJECTS = ('marker', 'cap', 'holder')
JOINTS = ('robot_shoulder_pan','robot_shoulder_lift','robot_elbow_flex',
          'robot_wrist_flex','robot_wrist_roll','robot_gripper')


@dataclass(frozen=True)
class SensorConfig:
    encoder_std_rad: float = .001
    position_std_m: float = .002
    axis_std_rad: float = .035
    calibration_bias_m: float = .001
    dropout_probability: float = .05
    max_delay_steps: int = 2
    monocular_noise_multiplier: float = 2.
    max_age_s: float = .32
    filter_alpha: float = .65
    translation_jitter_m: float = .01
    yaw_jitter_rad: float = .12

    def __post_init__(self):
        if min(self.encoder_std_rad,self.position_std_m,self.axis_std_rad,self.calibration_bias_m,self.translation_jitter_m,self.yaw_jitter_rad,self.monocular_noise_multiplier)<0:
            raise ValueError('Noise/randomization magnitudes cannot be negative')
        if not 0<=self.dropout_probability<=1 or self.max_delay_steps<0 or self.max_age_s<=0 or not 0<self.filter_alpha<=1:
            raise ValueError('Invalid sensor delay, dropout or filter settings')

    def signature(self):
        return hashlib.sha256(json.dumps(asdict(self),sort_keys=True).encode()).hexdigest()


def load_sensor_config(path=''):
    from pathlib import Path
    return SensorConfig(**json.loads(Path(path).read_text())) if path else SensorConfig()


def tensor(a,device):return torch.as_tensor(np.array(a,copy=True),dtype=torch.float32,device=device)


class RobotKinematics:
    """Batched FK from encoder angles, without reading simulator link poses."""
    def __init__(self,model,device='cpu'):
        self.device=device;self.model=model
        self.base=model.body('robot_mount').id
        self.joint_ids=[model.joint(name).id for name in JOINTS]
        self.low=tensor(model.actuator_ctrlrange[:,0],device)
        self.high=tensor(model.actuator_ctrlrange[:,1],device)
        self.joint_index={j:i for i,j in enumerate(self.joint_ids)}
        self.scales=torch.maximum(self.low.abs(),self.high.abs()).clamp_min(.1)
        self.ee_site=model.site('robot_gripperframe').id
        self.world_R=tensor(self.rotation(model.body_quat[self.base]),device)
        self.world_p=tensor(model.body_pos[self.base],device)
        self.ee_chain=self.chain(model.site_bodyid[self.ee_site])
        self.site_p=tensor(model.site_pos[self.ee_site],device)
        self.site_R=tensor(self.rotation(model.site_quat[self.ee_site]),device)
        self.cameras={}
        for name in ['eagle_eye','robot_wrist_camera']:
            c=model.camera(name).id;b=int(model.cam_bodyid[c])
            self.cameras[name]=(c,self.chain(b) if b else None)

    @staticmethod
    def rotation(quat):
        r=np.zeros(9);mujoco.mju_quat2Mat(r,quat);return r.reshape(3,3)

    def chain(self,body):
        chain=[]
        while body!=self.base:
            if body==0:raise ValueError('Expected a body under robot_mount')
            joints=[]
            for j in range(self.model.body_jntadr[body],self.model.body_jntadr[body]+self.model.body_jntnum[body]):
                if j not in self.joint_index:raise ValueError('Unexpected joint in FK chain')
                joints.append((self.joint_index[j],tensor(self.model.jnt_axis[j],self.device),
                               tensor(self.model.jnt_pos[j],self.device),float(self.model.qpos0[self.model.jnt_qposadr[j]])))
            chain.append((tensor(self.model.body_pos[body],self.device),tensor(self.rotation(self.model.body_quat[body]),self.device),joints))
            body=int(self.model.body_parentid[body])
        return list(reversed(chain))

    def transform(self,q,chain):
        n=len(q);p=torch.zeros(n,3,device=q.device);r=torch.eye(3,device=q.device).expand(n,3,3).clone()
        for bp,br,joints in chain:
            p=p+(r@bp.expand(n,3)[...,None]).squeeze(-1);r=r@br
            for i,axis,pivot,zero in joints:
                angle=q[:,i]-zero
                x,y,z=axis;skew=torch.stack([x*0,-z,y,z,x*0,-x,-y,x,x*0]).reshape(3,3)
                a=torch.eye(3,device=q.device)+angle.sin()[:,None,None]*skew+(1-angle.cos())[:,None,None]*(skew@skew)
                p=p+(r@(pivot-(a@pivot.expand(n,3)[...,None]).squeeze(-1))[...,None]).squeeze(-1)
                r=r@a
        return p,r

    def ee(self,q):
        p,r=self.transform(q,self.ee_chain)
        return p+(r@self.site_p[...,None]).squeeze(-1),r@self.site_R

    def camera(self,name,q):
        c,chain=self.cameras[name];m=self.model;n=len(q)
        if chain is None:
            # Fixed world camera expressed in robot_mount coordinates.
            p=self.world_R.T@(tensor(m.cam_pos[c],q.device)-self.world_p)
            r=self.world_R.T@tensor(self.rotation(m.cam_quat[c]),q.device)
            return p.expand(n,3),r.expand(n,3,3)
        p,r=self.transform(q,chain)
        p=p+(r@tensor(m.cam_pos[c],q.device)[...,None]).squeeze(-1)
        return p,r@tensor(self.rotation(m.cam_quat[c]),q.device)

    def to_base(self,p):return (p-self.world_p)@self.world_R
    def axis_to_base(self,a):return a@self.world_R


class ObservationBuilder:
    """Camera estimates and encoders in; fixed 42-float policy input out."""
    def __init__(self,n,kinematics,config=SensorConfig()):
        self.n=n;self.fk=kinematics;self.config=config;self.device=kinematics.device
        self.pos=torch.zeros(n,3,3,device=self.device)
        self.axis=torch.zeros_like(self.pos);self.axis[:,:,2]=1
        self.age=torch.full((n,3),1e3,device=self.device)
        self.confidence=torch.zeros(n,3,device=self.device)
        self.q=torch.zeros(n,6,device=self.device);self.velocity=torch.zeros_like(self.q)
        self.previous_action=torch.zeros_like(self.q)
        self.initialized=torch.zeros(n,dtype=torch.bool,device=self.device)
        self.previous_ee=torch.zeros(n,3,device=self.device)
        self.previous_R=torch.eye(3,device=self.device).expand(n,3,3).clone()
        self.held=torch.full((n,),-1,dtype=torch.long,device=self.device)
        self.output=torch.zeros(n,OBS_DIM,device=self.device)

    def reset(self,ids):
        self.initialized[ids]=False;self.age[ids]=1e3;self.confidence[ids]=0
        self.velocity[ids]=0;self.held[ids]=-1
        self.previous_action[ids]=0

    def update(self,ids,q,positions,axes,valid,confidence,measurement_age,dt=.04):
        if not bool(torch.isfinite(q).all()):raise ValueError('Non-finite encoder state')
        finite=torch.isfinite(positions).all(-1)&torch.isfinite(axes).all(-1)
        valid=valid&finite&(axes.norm(dim=-1)>.5)&(measurement_age>=0)&(measurement_age<=self.config.max_age_s)
        positions=torch.nan_to_num(positions);axes=F.normalize(torch.nan_to_num(axes),dim=-1)
        initialized=self.initialized[ids]
        velocity=(q-self.q[ids])/dt
        self.velocity[ids]=torch.where(initialized[:,None],.3*velocity+.7*self.velocity[ids],0.)
        ee,r=self.fk.ee(q)
        # Occluded grasps are predicted from encoder FK, never contact truth.
        previous=self.pos[ids];old_axis=self.axis[ids]
        delta=r@self.previous_R[ids].transpose(-1,-2)
        propagated=ee[:,None,:]+(delta[:,None]@(previous-self.previous_ee[ids,None,:])[...,None]).squeeze(-1)
        propagated_axis=(delta[:,None]@old_axis[...,None]).squeeze(-1)
        near=(previous[:,:2]-self.previous_ee[ids,None,:]).norm(dim=-1)
        candidate=near.argmin(-1)
        can_latch=(near.min(-1).values<.035)&(self.age[ids,:2].gather(1,candidate[:,None]).squeeze(1)<.12)&(q[:,-1]<.05)&initialized
        held=self.held[ids]
        held=torch.where((held<0)&can_latch,candidate,held)
        held=torch.where(q[:,-1]>.12,-1,held)
        held_mask=torch.arange(3,device=q.device)[None,:]==held[:,None]
        previous=torch.where(held_mask[:,:,None],propagated,previous)
        old_axis=torch.where(held_mask[:,:,None],propagated_axis,old_axis)
        # A visual contradiction clears an inferred grasp instead of trusting it.
        contradiction=held_mask&valid&((positions-previous).norm(dim=-1)>.025)
        held=torch.where(contradiction.any(-1),-1,held);self.held[ids]=held
        fresh=self.age[ids]>self.config.max_age_s
        alpha=torch.where(fresh,1.,self.config.filter_alpha)[:,:,None]
        self.pos[ids]=torch.where(valid[:,:,None],alpha*positions+(1-alpha)*previous,previous)
        self.axis[ids]=F.normalize(torch.where(valid[:,:,None],alpha*axes+(1-alpha)*old_axis,old_axis),dim=-1)
        self.age[ids]=torch.where(valid,measurement_age,self.age[ids]+dt)
        self.confidence[ids]=torch.where(valid,confidence.clamp(0,1),self.confidence[ids]*.8)
        trusted=self.age[ids]<=self.config.max_age_s
        relative=(self.pos[ids]-ee[:,None,:])/.35
        relative=torch.where(trusted[:,:,None],relative,0.)
        axis=torch.where(trusted[:,:,None],self.axis[ids],0.)
        objects=torch.cat([relative,axis],-1).flatten(1)
        self.output[ids]=torch.cat([q/self.fk.scales,self.velocity[ids]/8,objects,
            self.confidence[ids]*trusted,(self.age[ids]/self.config.max_age_s).clamp(0,1),self.previous_action[ids]],-1)
        self.q[ids]=q;self.previous_ee[ids]=ee;self.previous_R[ids]=r;self.initialized[ids]=True
        if not bool(torch.isfinite(self.output[ids]).all()):raise RuntimeError('Non-finite observation')
        return self.output[ids]


def limit_targets(requested,previous,low,high,dt=.04,feedback=None):
    speed=torch.tensor([1.,1.,1.,1.,1.,2.],device=requested.device)
    delta=(requested-previous).clamp(-speed*dt,speed*dt)
    target=previous+delta
    if feedback is not None:
        # Do not let command history integrate far beyond an obstructed joint.
        target=torch.maximum(torch.minimum(target,feedback+.12),feedback-.12)
    return torch.maximum(torch.minimum(target,high),low)


class SimulatedPoseSensor:
    """Visibility-limited camera pose estimates, corrupted before observation.

The model samples delayed and noisy estimates from the simulated camera views.
"""
    def __init__(self,n,fk,generator,config=SensorConfig()):
        self.n=n;self.fk=fk;self.generator=generator;self.config=config;self.device=fk.device
        self.length=config.max_delay_steps+1
        self.position=torch.zeros(n,self.length,3,3,device=self.device)
        self.axis=torch.zeros_like(self.position)
        self.valid=torch.zeros(n,self.length,3,dtype=torch.bool,device=self.device)
        self.quality=torch.zeros(n,self.length,3,device=self.device)
        self.bias=torch.zeros(n,1,3,device=self.device)
        self.tick=torch.zeros(n,dtype=torch.long,device=self.device)

    def normal(self,shape):return torch.randn(shape,device=self.device,generator=self.generator)

    def reset(self,ids):
        self.tick[ids]=0;self.valid[ids]=False
        self.bias[ids]=self.normal((len(ids),1,3))*self.config.calibration_bias_m

    def measure(self,ids,q,positions,axes):
        k=len(ids);visible=torch.zeros(k,3,dtype=torch.bool,device=self.device)
        views=torch.zeros(k,3,device=self.device)
        for name,(camera,_) in self.fk.cameras.items():
            cp,cr=self.fk.camera(name,q)
            local=(cr.transpose(-1,-2)[:,None]@(positions-cp[:,None,:])[...,None]).squeeze(-1)
            depth=-local[:,:,2];tan=np.tan(np.deg2rad(self.fk.model.cam_fovy[camera]/2))
            width,height=self.fk.model.cam_resolution[camera];aspect=width/height
            inside=(depth>.03)&(depth<1.5)&(local[:,:,0].abs()<depth*tan*aspect*.95)&(local[:,:,1].abs()<depth*tan*.95)
            # Conservative occlusion by the main arm links. The wrist camera's
            # own housing is excluded; random dropouts cover finger occlusion.
            for body in ['robot_shoulder','robot_upper_arm','robot_lower_arm']:
                try:chain=self.fk.chain(self.fk.model.body(body).id)
                except (KeyError,ValueError):continue
                center,_=self.fk.transform(q,chain)
                ray=positions-cp[:,None,:]
                t=((center[:,None,:]-cp[:,None,:])*ray).sum(-1)/ray.square().sum(-1).clamp_min(1e-8)
                closest=cp[:,None,:]+t[:,:,None]*ray
                blocked=((closest-center[:,None,:]).norm(dim=-1)<.025)&(t>.1)&(t<.9)
                inside&=~blocked
            visible|=inside;views+=inside.float()
        visible&=torch.rand((k,3),device=self.device,generator=self.generator)>self.config.dropout_probability
        # Holder target is a calibrated stationary fixture, available without
        # object detection. Its calibration uncertainty is still randomized.
        visible[:,2]=True
        uncertainty=torch.where(views<2,self.config.monocular_noise_multiplier,1.)[:,:,None]
        measured=positions+self.bias[ids]+self.normal((k,3,3))*self.config.position_std_m*uncertainty
        measured_axes=F.normalize(axes+self.normal((k,3,3))*self.config.axis_std_rad*uncertainty,dim=-1)
        measured[:,2]=positions[:,2]+self.bias[ids,0];measured_axes[:,2]=axes[:,2]
        quality=torch.where(views<2,.55,.9)*(.8+.2*torch.rand((k,3),device=self.device,generator=self.generator))
        quality[:,2]=1
        slot=self.tick[ids]%self.length
        self.position[ids,slot]=measured;self.axis[ids,slot]=measured_axes;self.valid[ids,slot]=visible;self.quality[ids,slot]=quality
        delay=torch.randint(self.length,(k,),device=self.device,generator=self.generator)
        delay=torch.minimum(delay,self.tick[ids])
        chosen=(slot-delay)%self.length
        p=self.position[ids,chosen].clone();a=self.axis[ids,chosen].clone();v=self.valid[ids,chosen].clone()
        # Fixture calibration is not a delayed image measurement.
        p[:,2]=measured[:,2];a[:,2]=measured_axes[:,2];v[:,2]=True
        ages=delay.float()[:,None].expand(k,3).clone()*.04;ages[:,2]=0
        self.tick[ids]+=1
        confidence=torch.where(v,self.quality[ids,chosen],0.);confidence[:,2]=1
        return p,a,v,confidence,ages
