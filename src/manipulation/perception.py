"""Markerless endpoint detection and calibrated multi-camera pose estimation.

The detector is supervised separately from RL. It predicts four semantic image
points: marker tip/butt and cap mouth/closed end. The policy sees only the pose
estimates produced here, never the images or heatmaps.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

KEYPOINTS=('marker_tip','marker_butt','cap_mouth','cap_closed')
IMAGE_SIZE=(224,128)
LENGTHS=(.12554,.052)


class KeypointNet(nn.Module):
    def __init__(self):
        super().__init__()
        def block(a,b,stride=1):
            return nn.Sequential(nn.Conv2d(a,b,3,stride,1),nn.ReLU(),nn.Conv2d(b,b,3,1,1),nn.ReLU())
        self.stem=block(3,12);self.down1=block(12,24,2)
        self.down2=block(24,48,2);self.down3=block(48,72,2)
        self.context=block(72,96,2)
        self.up3=block(96+72,72);self.up2=block(72+48,48)
        self.up1=block(48+24,24);self.up0=block(24+12,12)
        self.heatmaps=nn.Conv2d(12,4,1);self.visible=nn.Linear(96,4)

    def forward(self,image):
        x0=self.stem(image);x1=self.down1(x0);x2=self.down2(x1);x3=self.down3(x2);context=self.context(x3)
        def up(x,skip,block):
            return block(torch.cat([F.interpolate(x,size=skip.shape[-2:],mode='bilinear',align_corners=False),skip],1))
        x=up(context,x3,self.up3);x=up(x,x2,self.up2);x=up(x,x1,self.up1);x=up(x,x0,self.up0)
        return self.heatmaps(x),self.visible(context.mean((-2,-1)))

    @staticmethod
    def coordinates(heatmap):
        n,k,h,w=heatmap.shape
        probability=heatmap.flatten(2).softmax(-1)
        y,x=torch.meshgrid(torch.linspace(0,1,h,device=heatmap.device),torch.linspace(0,1,w,device=heatmap.device),indexing='ij')
        return torch.stack([(probability*x.flatten()).sum(-1),(probability*y.flatten()).sum(-1)],-1)


def detection_loss(model,images,points,visibility):
    logits,confidence=model(images);n,k,h,w=logits.shape
    y,x=torch.meshgrid(torch.linspace(0,1,h,device=images.device),torch.linspace(0,1,w,device=images.device),indexing='ij')
    distance=((x[None,None]-points[:,:,0,None,None])*w)**2+((y[None,None]-points[:,:,1,None,None])*h)**2
    target=(-distance/(2*1.5**2)).flatten(2).softmax(-1)
    point_loss=-(target*logits.flatten(2).log_softmax(-1)).sum(-1)
    coordinates=model.coordinates(logits)
    coordinate_loss=((coordinates-points).abs().sum(-1)*visibility).sum()/visibility.sum().clamp_min(1)
    return (point_loss*visibility).sum()/visibility.sum().clamp_min(1)+10*coordinate_loss+F.binary_cross_entropy_with_logits(confidence,visibility)


class EndpointDetector:
    def __init__(self,path,device='cpu'):
        data=torch.load(path,map_location=device,weights_only=False)
        if data.get('architecture')!='unet_v2':raise ValueError('Retrain the markerless detector with train_perception.py')
        if data.get('keypoints')!=KEYPOINTS:raise ValueError('Incompatible markerless detector labels')
        self.device=device;self.model=KeypointNet().to(device);self.model.load_state_dict(data['model']);self.model.eval()

    @torch.no_grad()
    def predict(self,rgb):
        image=torch.as_tensor(np.ascontiguousarray(rgb),device=self.device).permute(2,0,1)[None].float()/255
        image=F.interpolate(image,size=(IMAGE_SIZE[1],IMAGE_SIZE[0]),mode='bilinear',align_corners=False)
        heatmap,confidence=self.model(image)
        coordinates=self.model.coordinates(heatmap)
        h,w=heatmap.shape[-2:]
        y,x=torch.meshgrid(torch.linspace(0,1,h,device=self.device),torch.linspace(0,1,w,device=self.device),indexing='ij')
        probability=heatmap.flatten(2).softmax(-1)
        second=(probability*(x.square()+y.square()).flatten()).sum(-1)
        variance=(second-coordinates.square().sum(-1)).clamp_min(0)
        # Visibility alone is not localization certainty: suppress broad or
        # multimodal heatmaps instead of confidently averaging two objects.
        localization_quality=torch.exp(-variance/(.04**2))
        points=coordinates[0].cpu().numpy()*np.array([rgb.shape[1]-1,rgb.shape[0]-1])
        scores = (confidence.sigmoid()*localization_quality)[0].cpu().numpy()
        return points, scores


def camera_transform(camera,q,fk):
    transform=np.asarray(camera['T_parent_optical'],dtype=np.float64)
    if camera['parent_frame']=='robot_mount':return transform
    if camera['parent_frame']!='gripperframe':raise ValueError('Unknown camera parent frame')
    with torch.no_grad():p,r=fk.ee(torch.as_tensor(q,dtype=torch.float32)[None])
    base=np.eye(4);base[:3,:3]=r[0].numpy();base[:3,3]=p[0].numpy()
    return base@transform


class MarkerlessLocalizer:
    def __init__(self,calibration):
        self.calibration=calibration

    def estimate(self,frames,fk,predicted_positions,predicted_axes,ages,held=-1):
        """Frames carry capture-time joint angles, pixels, confidences and ages.

Two visible views triangulate endpoints. A single view uses the calibrated
initial tabletop plane or the previous/encoder-propagated pose as a depth
prior; monocular depth is not treated as an exact measurement.
"""
        import cv2
        positions=np.zeros((3,3));axes=np.tile([0.,0.,1.],(3,1));valid=np.zeros(3,bool)
        confidence=np.zeros(3);measurement_age=np.zeros(3)
        for obj,length in enumerate(LENGTHS):
            views=[]
            for name,frame in frames.items():
                camera=self.calibration['cameras'][name]
                if np.min(frame['confidence'][obj*2:obj*2+2])<.55:continue
                if frame['age_s']>.16:continue
                transform=camera_transform(camera,frame['joint_positions_rad_at_capture'],fk)
                pixels=np.asarray(frame['points_px'],dtype=float)[obj*2:obj*2+2]
                uv=cv2.undistortPoints(pixels[:,None,:],np.asarray(camera['K']),np.asarray(camera['distortion'])).reshape(2,2)
                rays=np.c_[uv,np.ones(2)]@transform[:3,:3].T
                rays/=np.linalg.norm(rays,axis=-1,keepdims=True)
                views.append((transform[:3,3],rays,float(frame['age_s']),float(np.min(frame['confidence'][obj*2:obj*2+2]))))
            if not views:continue
            points=[];stereo=len(views)>1
            for endpoint in range(2):
                if stereo:
                    a=np.zeros((3,3));b=np.zeros(3)
                    for origin,rays,_,weight in views:
                        projection=np.eye(3)-np.outer(rays[endpoint],rays[endpoint])
                        a+=weight*projection;b+=weight*projection@origin
                    if np.linalg.cond(a)>1e4:stereo=False;points=[];break
                    point=np.linalg.solve(a,b)
                    if any(np.dot(point-origin,rays[endpoint])<=0 for origin,rays,_,_ in views):points=[];break
                    points.append(point)
            if not stereo:
                origin,rays,_,_=max(views,key=lambda x:x[3]);points=[]
                for endpoint,sign in enumerate([-1,1]):
                    ray=rays[endpoint]
                    if ages[obj]>.32 and held!=obj:
                        # Initial unmodified marker/cap lies on the measured table.
                        z=float(self.calibration['table_z_base_m'])+(.00615 if obj==0 else .0063)
                        if abs(ray[2])<1e-6:break
                        depth=(z-origin[2])/ray[2]
                    else:
                        prior=predicted_positions[obj]+sign*length*.5*predicted_axes[obj]
                        depth=np.dot(prior-origin,ray)
                    if depth<=0:break
                    points.append(origin+depth*ray)
            if len(points)!=2:continue
            distance=np.linalg.norm(points[1]-points[0])
            if not .65*length<distance<1.35*length:continue
            if stereo:
                residual=max(np.linalg.norm(np.cross(point-origin,rays[e])) for origin,rays,_,_ in views for e,point in enumerate(points))
                if residual>.005:continue
            positions[obj]=np.mean(points,axis=0);axes[obj]=(points[1]-points[0])/distance
            valid[obj]=True;confidence[obj]=min(v[3] for v in views)*(1 if stereo else .6)
            measurement_age[obj]=max(v[2] for v in views)
        positions[2]=self.calibration['holder_target_base_m'];axes[2]=self.calibration['holder_axis_base']
        valid[2]=True;confidence[2]=1
        return positions,axes,valid,confidence,measurement_age
