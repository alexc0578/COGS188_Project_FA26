"""PPO and a compact single-task TD-MPC2 implementation.

TD-MPC2 reference: Hansen et al., ICLR 2024, https://arxiv.org/abs/2310.16828.
Uses SimNorm, distributional reward/Q heads, a Q ensemble, latent consistency,
a stochastic policy prior and MPPI. This implementation omits multitask support,
uses an EMA target encoder, and uses a fixed entropy coefficient.
"""
import copy
import math
import torch
from torch import nn
from torch.nn import functional as F
from .observations import OBS_DIM


def mlp(inp,out,width=256):
    return nn.Sequential(nn.Linear(inp,width),nn.LayerNorm(width),nn.Mish(),nn.Linear(width,width),nn.Mish(),nn.Linear(width,out))


class Policy(nn.Module):
    def __init__(self,obs=OBS_DIM,act=6):
        super().__init__();self.actor=mlp(obs,act);self.critic=mlp(obs,1)
        self.log_std=nn.Parameter(torch.full((act,),-2.5))
    def mean(self,obs):return self.actor(obs).tanh()
    def forward(self,obs,action=None,deterministic=False):
        dist=torch.distributions.Normal(self.actor(obs),self.log_std.clamp(-5,1).exp())
        if action is None:
            raw=dist.mean if deterministic else dist.rsample();action=raw.tanh()
        else:raw=action.clamp(-.999999,.999999).atanh()
        logp=(dist.log_prob(raw)-(1-action.square()+1e-6).log()).sum(-1)
        return action,logp,dist.entropy().sum(-1),self.critic(obs).squeeze(-1)


class SimNorm(nn.Module):
    def forward(self,x):return x.reshape(*x.shape[:-1],-1,8).softmax(-1).reshape_as(x)


def symlog(x):return x.sign()*torch.log1p(x.abs())
def symexp(x):return x.sign()*torch.expm1(x.abs())


def twohot_loss(logits,target):
    bins=logits.shape[-1];x=((symlog(target).clamp(-10,10)+10)/20*(bins-1))
    lo=x.floor().long();hi=(lo+1).clamp_max(bins-1);weight=x-lo
    logp=logits.log_softmax(-1)
    return -(1-weight)*logp.gather(-1,lo[...,None]).squeeze(-1)-weight*logp.gather(-1,hi[...,None]).squeeze(-1)


def decode(logits):
    support=torch.linspace(-10,10,logits.shape[-1],device=logits.device)
    return symexp((logits.softmax(-1)*support).sum(-1))


class WorldModel(nn.Module):
    def __init__(self,obs=OBS_DIM,act=6,latent=128,bins=101):
        super().__init__();self.encoder=nn.Sequential(mlp(obs,latent),SimNorm())
        self.dynamics=nn.Sequential(mlp(latent+act,latent),SimNorm())
        self.reward=mlp(latent+act,bins)
        self.qs=nn.ModuleList([mlp(latent+act,bins) for _ in range(5)])
        self.prior=mlp(latent,act*2)
        self.latent,self.act=latent,act
        for head in [self.reward,*self.qs]:
            nn.init.zeros_(head[-1].weight);nn.init.zeros_(head[-1].bias)
    def pi(self,z,deterministic=False):
        mean,logstd=self.prior(z).chunk(2,-1);logstd=-5+6*(logstd.tanh()+1)/2
        dist=torch.distributions.Normal(mean,logstd.exp())
        raw=mean if deterministic else dist.rsample();a=raw.tanh()
        lp=(dist.log_prob(raw)-(1-a.square()+1e-6).log()).sum(-1)
        return a,lp
    def q(self,z,a,minimum=True):
        x=torch.cat([z,a],-1);values=torch.stack([decode(q(x)) for q in self.qs])
        if not minimum:return values
        pair=torch.randperm(len(self.qs),device=z.device)[:2]
        return values[pair].min(0).values


class TDMPC2:
    def __init__(self,device='cpu',horizon=3,samples=128,iterations=3,obs_dim=OBS_DIM):
        self.device=torch.device(device);self.model=WorldModel(obs=obs_dim).to(device)
        self.target=copy.deepcopy(self.model).requires_grad_(False)
        world_params=[p for name,p in self.model.named_parameters() if not name.startswith('prior.')]
        self.optimizer=torch.optim.Adam(world_params,lr=3e-4)
        self.pi_optimizer=torch.optim.Adam(self.model.prior.parameters(),lr=3e-4)
        self.horizon,self.samples,self.iterations=horizon,samples,iterations
        self.prev=None;self.scale=1.;self.gamma=.99

    def mean(self,obs):return self.model.pi(self.model.encoder(obs),True)[0]

    @torch.no_grad()
    def act(self,obs,reset=None,deterministic=False):
        z=self.model.encoder(obs);n=len(obs);h=self.horizon;k=self.samples
        if self.prev is None or len(self.prev)!=n:self.prev=torch.zeros(n,h,6,device=self.device)
        mean=torch.cat([self.prev[:,1:],torch.zeros(n,1,6,device=self.device)],1)
        if reset is not None:mean[reset]=0
        std=torch.full_like(mean,.3)
        # Seed plans with the demonstration-warmed policy, including rollout dynamics.
        zp=z.clone();prior=[]
        for _ in range(h):
            a,_=self.model.pi(zp,True);prior.append(a);zp=self.model.dynamics(torch.cat([zp,a],-1))
        prior=torch.stack(prior,1);mean=.5*mean+.5*prior
        for _ in range(self.iterations):
            plans=(mean[:,None]+std[:,None]*torch.randn(n,k,h,6,device=self.device)).clamp(-1,1)
            plans[:,0]=prior
            zz=z[:,None].expand(n,k,-1).reshape(n*k,-1)
            value=torch.zeros(n*k,device=self.device)
            for t in range(h):
                a=plans[:,:,t].reshape(n*k,6);x=torch.cat([zz,a],-1)
                value+=self.gamma**t*decode(self.model.reward(x));zz=self.model.dynamics(x)
            a,_=self.model.pi(zz,True);value+=self.gamma**h*self.model.q(zz,a)
            value=value.reshape(n,k);elite=value.topk(min(16,k),dim=1).indices
            traj=plans.gather(1,elite[:,:,None,None].expand(-1,-1,h,6))
            score=value.gather(1,elite);weights=((score-score.max(1,keepdim=True).values)/.5).softmax(1)
            mean=(weights[:,:,None,None]*traj).sum(1)
            std=(weights[:,:,None,None]*(traj-mean[:,None]).square()).sum(1).sqrt().clamp(.05,.5)
        self.prev=mean
        action=mean[:,0]
        if not deterministic:action=(action+.03*torch.randn_like(action)).clamp(-1,1)
        return action

    def update(self,batch):
        obs,actions,rewards,next_obs,terminal=batch
        h=actions.shape[0];z=self.model.encoder(obs[0]);latents=[z.detach()];loss=0.
        with torch.no_grad():
            goal=self.target.encoder(next_obs)
            na,nlp=self.model.pi(goal)
            target=rewards+self.gamma*(~terminal).float()*(self.target.q(goal,na)-1e-4*nlp)
        for t in range(h):
            x=torch.cat([z,actions[t]],-1)
            reward_loss=twohot_loss(self.model.reward(x),rewards[t]).mean()
            q_loss=torch.stack([twohot_loss(q(x),target[t]).mean() for q in self.model.qs]).mean()
            predicted=self.model.dynamics(x)
            consistency=F.mse_loss(predicted,goal[t])
            loss=loss+.5**t*(20*consistency+.1*reward_loss+.1*q_loss)
            z=predicted;latents.append(z.detach())
        self.optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(self.model.parameters(),20);self.optimizer.step()
        z=torch.cat(latents)
        for q in self.model.qs:q.requires_grad_(False)
        a,lp=self.model.pi(z);q=self.model.q(z,a,False).mean(0)
        with torch.no_grad():self.scale=.99*self.scale+.01*max(float(q.abs().quantile(.95)),1.)
        pi_loss=(1e-4*lp-q/self.scale).mean()
        self.pi_optimizer.zero_grad();pi_loss.backward();nn.utils.clip_grad_norm_(self.model.prior.parameters(),20);self.pi_optimizer.step()
        for q in self.model.qs:q.requires_grad_(True)
        with torch.no_grad():
            for p,t in zip(self.model.parameters(),self.target.parameters()):t.lerp_(p,.01)
        return {'model_loss':float(loss.detach()),'policy_loss':float(pi_loss.detach())}

    def state_dict(self):
        return {'model':self.model.state_dict(),'target':self.target.state_dict(),
                'optimizer':self.optimizer.state_dict(),'pi_optimizer':self.pi_optimizer.state_dict(),
                'scale':self.scale,'horizon':self.horizon,'samples':self.samples,'iterations':self.iterations}

    def load_state_dict(self,state):
        self.model.load_state_dict(state['model']);self.target.load_state_dict(state['target'])
        self.optimizer.load_state_dict(state['optimizer']);self.pi_optimizer.load_state_dict(state['pi_optimizer']);self.scale=state['scale']


class Replay:
    """Episode-safe replay with explicit links, including parallel worlds."""
    def __init__(self,capacity=100000,device='cpu',obs_dim=OBS_DIM):
        self.capacity=capacity;self.device=device;self.pos=0;self.size=0;self.last={};self.serial=0
        self.obs=torch.zeros(capacity,obs_dim,device=device);self.action=torch.zeros(capacity,6,device=device)
        self.next_obs=torch.zeros_like(self.obs);self.reward=torch.zeros(capacity,device=device)
        self.terminal=torch.zeros(capacity,dtype=torch.bool,device=device)
        self.link=torch.full((capacity,),-1,dtype=torch.long,device=device)
        self.generation=torch.full((capacity,),-1,dtype=torch.long,device=device)
        self.link_generation=torch.full_like(self.generation,-1)
    def add(self,obs,action,reward,next_obs,terminal,end,streams=None):
        n=len(obs);idx=(torch.arange(n,device=self.device)+self.pos)%self.capacity
        self.obs[idx]=obs.detach();self.action[idx]=action.detach();self.reward[idx]=reward.detach()
        self.next_obs[idx]=next_obs.detach();self.terminal[idx]=terminal;self.link[idx]=-1
        for j,i in enumerate(idx.tolist()):
            stream=j if streams is None else int(streams[j]);self.serial+=1;self.generation[i]=self.serial
            if stream in self.last:
                prev,gen=self.last[stream]
                if int(self.generation[prev])==gen and prev!=i:
                    self.link[prev]=i;self.link_generation[prev]=self.serial
            if bool(end[j]):self.last.pop(stream,None)
            else:self.last[stream]=(i,self.serial)
        self.pos=(self.pos+n)%self.capacity;self.size=min(self.capacity,self.size+n)
    def sample(self,batch=256,horizon=3):
        starts=torch.arange(self.size,device=self.device);paths=[starts]
        valid=torch.ones_like(starts,dtype=torch.bool)
        for _ in range(horizon-1):
            prev=paths[-1];nxt=self.link[prev];safe=nxt.clamp_min(0)
            valid&=(nxt>=0)&(self.generation[safe]==self.link_generation[prev])&~self.terminal[prev]
            paths.append(safe)
        candidates=starts[valid]
        if not len(candidates):return None
        selected=candidates[torch.randint(len(candidates),(batch,),device=self.device)]
        indices=[selected]
        for _ in range(horizon-1):indices.append(self.link[indices[-1]])
        i=torch.stack(indices)
        return self.obs[i],self.action[i],self.reward[i],self.next_obs[i],self.terminal[i]
