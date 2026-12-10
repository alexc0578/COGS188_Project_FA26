"""Replay a trained policy using simulated sensor packets or rendered images."""
import argparse
import json
from pathlib import Path
import sys
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from manipulation.replay import ReplayPolicy,simulation_calibration
from manipulation.perception import EndpointDetector
from manipulation.env import BatchTask
from manipulation.train import read_demos

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',required=True);p.add_argument('--steps',type=int,default=100)
    p.add_argument('--output',default='outputs/replay/sim_packets.jsonl');p.add_argument('--detector',help='Use actual rendered RGB and markerless detection instead of simulated pose packets');a=p.parse_args();torch.set_num_threads(1)
    calibration=simulation_calibration()
    renderer=None;detector=None
    if a.detector:
        detector=EndpointDetector(a.detector)
        for camera in calibration['cameras'].values():
            width,height=camera['resolution'];sx,sy=448/width,252/height
            camera['K'][0]=[v*sx for v in camera['K'][0]];camera['K'][1]=[v*sy for v in camera['K'][1]]
            camera['resolution']=[448,252]
    policy=ReplayPolicy(a.checkpoint,calibration)
    sensors = policy.builder.config
    reference = policy.motion.reference if policy.motion is not None else None
    env=BatchTask(demos=read_demos('outputs/demos/ik.pt', sensors), sensor_config=sensors, reference=reference)
    latest={};original=env.observer.update
    def capture(ids,q,positions,axes,valid,confidence,age,dt=.04):
        latest.clear();latest.update(joint_positions_rad=q[0].tolist(),pose_estimates={})
        for i,name in enumerate(['marker','cap','holder']):
            latest['pose_estimates'][name]={'position_base_m':positions[0,i].tolist(),'axis_base':axes[0,i].tolist(),
                                          'valid':bool(valid[0,i]),'confidence':float(confidence[0,i]),'age_s':float(age[0,i])}
        return original(ids,q,positions,axes,valid,confidence,age,dt)
    env.observer.update=capture;env.reset(evaluation=True)
    if detector:
        import mujoco
        renderer=mujoco.Renderer(env.model,height=252,width=448)
    output=Path(a.output);output.parent.mkdir(parents=True,exist_ok=True);maximum=0.;tracked=0
    with output.open('w') as log:
        for step in range(a.steps):
            packet=dict(latest,timestamp_s=step*.04)
            if detector:
                frames={}
                for name in calibration['cameras']:
                    renderer.update_scene(env.datas[0],camera=name)
                    rgb=renderer.render();points,confidence=detector.predict(rgb)
                    frames[name]={'points_px':points.tolist(),'confidence':confidence.tolist(),
                                  'age_s':0.,'joint_positions_rad_at_capture':env.datas[0].qpos[env.qadr].tolist()}
                packet={'timestamp_s':step*.04,'joint_positions_rad':latest['joint_positions_rad'],'camera_frames':frames}
            result=policy.act(packet);tracked+=result['tracking_ok']
            difference=(torch.tensor(result['observation'])-env.features()[0][0]).abs().max()
            maximum=max(maximum,float(difference))
            if not detector and difference>.01:raise RuntimeError(f'Replay observation mismatch: {difference}')
            log.write(json.dumps(packet)+'\n')
            targets=torch.tensor(result['joint_targets_rad'])[None]
            action=(targets-env.low)/(env.high-env.low)*2-1 if reference is None else torch.tensor(result['policy_action'])[None]
            _,_,term,trunc,_=env.step(action)
            if bool((term|trunc)[0]):break
    if renderer:renderer.close()
    if detector:print(f'Rendered-image replay: {step+1} steps, tracking available {tracked}/{step+1}; no ground-truth object state was sent to the policy')
    else:print(f'Shared observation bridge passed {step+1} steps; max difference {maximum:.6f}')
    print(output)
