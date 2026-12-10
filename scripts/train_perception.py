"""Generate markerless RGB/keypoint examples or train the separate pose detector.

Labelled simulation datasets use the images/points/visible .pt format. This is supervised perception training; RL never receives image pixels.
"""
import argparse
from pathlib import Path
import sys
import time
import numpy as np
import mujoco
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from manipulation.env import SCENE
from manipulation.perception import KeypointNet,KEYPOINTS,IMAGE_SIZE,detection_loss
from manipulation.train import read_demos


def generate(path,samples,seed):
    rng=np.random.default_rng(seed);data=read_demos('outputs/demos/ik.pt')
    model=mujoco.MjModel.from_xml_path(str(SCENE));state=mujoco.MjData(model)
    bodies=[model.body(name).id for name in ['marker','cap']]
    offsets=[.06277,.026];images=[];points=[];visible=[]
    width,height=448,252
    with mujoco.Renderer(model,height=height,width=width) as renderer:
        for sample in range(samples):
            index=int(rng.integers(len(data['qpos'])))
            state.qpos[:]=data['qpos'][index].numpy();state.qvel[:]=0
            for name in ['marker','cap']:
                adr=model.joint(name+'_free').qposadr[0]
                if state.qpos[adr+2]<.78:state.qpos[adr:adr+2]+=rng.uniform(-.02,.02,2)
            # Appearance varies without adding fiducials or changing collisions.
            for name,lo,hi in [('marker_mat',.03,.6),('cap_mat',.01,.2),('table_mat',.6,.98)]:
                mat=model.material(name).id;value=rng.uniform(lo,hi)
                model.mat_rgba[mat,:3]=np.clip(value+rng.uniform(-.03,.03,3),0,1)
            model.light_diffuse[:]=rng.uniform(.6,1.3,size=model.light_diffuse.shape)
            mujoco.mj_forward(model,state)
            world=[]
            for body,half in zip(bodies,offsets):
                axis=state.xmat[body].reshape(3,3)[:,2];center=state.xpos[body]
                world.extend([center-half*axis,center+half*axis])
            world=np.asarray(world)
            for camera_name in ['eagle_eye','robot_wrist_camera']:
                c=model.camera(camera_name).id;r=state.cam_xmat[c].reshape(3,3)
                local=(world-state.cam_xpos[c])@r;depth=-local[:,2]
                fy=height/(2*np.tan(np.deg2rad(model.cam_fovy[c]/2)))
                pixels=np.c_[width/2+fy*local[:,0]/depth,height/2-fy*local[:,1]/depth]
                mask=(depth>.01)&(pixels[:,0]>=0)&(pixels[:,0]<width)&(pixels[:,1]>=0)&(pixels[:,1]<height)
                renderer.update_scene(state,camera=camera_name);rgb=renderer.render().copy()
                renderer.enable_segmentation_rendering();renderer.update_scene(state,camera=camera_name);seg=renderer.render().copy();renderer.disable_segmentation_rendering()
                for key,pixel in enumerate(pixels):
                    if not mask[key]:continue
                    x,y=np.rint(pixel).astype(int);region=seg[max(0,y-3):min(height,y+4),max(0,x-3):min(width,x+4)]
                    ids=region[...,0];types=region[...,1]
                    safe=np.clip(ids,0,model.ngeom-1)
                    mask[key]=bool(((types==int(mujoco.mjtObj.mjOBJ_GEOM))&(ids>=0)&(model.geom_bodyid[safe]==bodies[key//2])).any())
                images.append(torch.tensor(rgb));points.append(torch.tensor(np.clip(np.nan_to_num(pixels/np.array([width-1,height-1])),0,1),dtype=torch.float32));visible.append(torch.tensor(mask,dtype=torch.float32))
            if (sample+1)%25==0:print(f'Rendered {sample+1}/{samples} poses',flush=True)
    path.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'images':torch.stack(images),'points':torch.stack(points),'visible':torch.stack(visible),
                'keypoints':KEYPOINTS,'source':'synthetic','schema_version':1},path)
    print(f'Saved {len(images)} labelled camera frames to {path}')


def train(paths,output,seconds,device,seed):
    torch.set_num_threads(1);torch.manual_seed(seed)
    datasets=[torch.load(p,map_location='cpu',weights_only=False) for p in paths]
    if any(d['keypoints']!=KEYPOINTS for d in datasets):raise ValueError('Wrong endpoint label order')
    images=torch.cat([d['images'] for d in datasets]);points=torch.cat([d['points'] for d in datasets]);visible=torch.cat([d['visible'] for d in datasets])
    if len(images)<10:raise ValueError('At least ten labelled images are needed for a train/validation split')
    split=torch.randperm(len(images));count=max(2,len(images)//5);validation=split[:count];training=split[count:]
    model=KeypointNet().to(device);optimizer=torch.optim.Adam(model.parameters(),lr=3e-4)
    start=time.perf_counter();updates=0
    while time.perf_counter()-start<seconds:
        ids=training[torch.randint(len(training),(min(16,len(training)),))]
        batch=images[ids].to(device).permute(0,3,1,2).float()/255
        batch=F.interpolate(batch,size=(IMAGE_SIZE[1],IMAGE_SIZE[0]),mode='bilinear',align_corners=False)
        batch=(batch*torch.empty(len(batch),1,1,1,device=device).uniform_(.6,1.4)+torch.randn_like(batch)*.025).clamp(0,1)
        loss=detection_loss(model,batch,points[ids].to(device),visible[ids].to(device))
        optimizer.zero_grad();loss.backward();optimizer.step();updates+=1
    model.eval();errors=[]
    with torch.no_grad():
        for ids in validation.split(16):
            batch=images[ids].to(device).permute(0,3,1,2).float()/255
            heatmap,_=model(F.interpolate(batch,size=(IMAGE_SIZE[1],IMAGE_SIZE[0]),mode='bilinear',align_corners=False))
            error=(model.coordinates(heatmap)-points[ids].to(device)).norm(dim=-1)
            errors.extend(error[visible[ids].to(device).bool()].cpu().tolist())
    report={'updates':updates,'seconds':time.perf_counter()-start,'validation_mean_normalized_error':float(np.mean(errors)) if errors else None,
            'sources':[d.get('source','unspecified') for d in datasets],'validation_images':len(validation)}
    output.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'model':model.state_dict(),'keypoints':KEYPOINTS,'report':report,'schema_version':1,'architecture':'unet_v2'},output)
    print(report);print(output)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--generate',action='store_true')
    p.add_argument('--dataset',action='append');p.add_argument('--samples',type=int,default=500)
    p.add_argument('--seconds',type=float,default=300);p.add_argument('--device',default='cpu');p.add_argument('--seed',type=int,default=7)
    p.add_argument('--output');a=p.parse_args()
    if a.generate:generate(Path(a.output or 'outputs/perception/synthetic.pt'),a.samples,a.seed)
    else:train(a.dataset or ['outputs/perception/synthetic.pt'],Path(a.output or 'outputs/perception/keypoints.pt'),a.seconds,a.device,a.seed)
