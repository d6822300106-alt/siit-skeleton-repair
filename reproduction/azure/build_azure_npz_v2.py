"""Build Azure Kinect Walking 40-frame windows (Kinect v1 20-joint order) from the Zenodo release.

Each stream (SUBJECT_ACTION_TRAJECTORY_SENSOR.csv) keeps its tracked frames (single body); the
sequence is resampled by device_timestamp to 20 Hz and cut into
non-overlapping 2-second windows (40 samples, linear interpolation). Units mm -> m.
Coordinates: Azure camera space (x right, y down, z forward) is rotated 180 deg about z (x and y
negated) to Kinect space (x to the sensor's left, y up, z forward); both are right-handed, so no mirror.
Left/right labels follow the Kinect v1 rule (the body is assumed to face the sensor): in frames where
the person faces away from the camera (nose farther than head along z), left and right joints are
swapped. X_hip subtracts the pelvis.
Metadata keeps subject, action, trajectory, sensor, stream id and walk id (subject, action, trajectory;
both sensors of one walk share a walk id).
"""
import argparse, csv, glob, hashlib, json, os
import numpy as np
MAP=['PELVIS','SPINE_NAVAL','NECK','HEAD','SHOULDER_LEFT','ELBOW_LEFT','WRIST_LEFT','HAND_LEFT',
     'SHOULDER_RIGHT','ELBOW_RIGHT','WRIST_RIGHT','HAND_RIGHT','HIP_LEFT','KNEE_LEFT','ANKLE_LEFT','FOOT_LEFT',
     'HIP_RIGHT','KNEE_RIGHT','ANKLE_RIGHT','FOOT_RIGHT']
SWAP=[0,1,2,3,8,9,10,11,4,5,6,7,16,17,18,19,12,13,14,15]   # Kinect v1 left<->right
def parse(cell):
    v=json.loads(cell)
    if not v: return None
    if isinstance(v[0],list):
        return None if len(v)!=1 else v[0]
    return v
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--subjects',required=True); ap.add_argument('--out',required=True); ap.add_argument('--spine-chest-for-shoulder-center',action='store_true'); a=ap.parse_args()
    mapping=list(MAP)
    if a.spine_chest_for_shoulder_center: mapping[2]='SPINE_CHEST'
    X=[];meta=[];walks={};streams=[];nback=0;nall=0
    for f in sorted(glob.glob(os.path.join(a.subjects,'*','*.csv'))):
        name=os.path.basename(f)[:-4]; subj,act,traj,sens=name.split('_')
        rows=list(csv.reader(open(f),delimiter=';')); head=rows[0]; col={h:i for i,h in enumerate(head)}
        fid=[];ts=[];pts=[]
        for r in rows[1:]:
            if len(r)<len(head)-1: continue
            p=[parse(r[col[j]]) for j in mapping+['NOSE']]
            if any(q is None for q in p): continue
            nose,p=p[-1],p[:-1]
            if nose[2]>p[3][2]: p=[p[i] for i in SWAP]; nback+=1   # facing away -> Kinect v1 labels
            nall+=1
            fid.append(int(r[0])); ts.append(int(r[1])/1e6); pts.append(p)
        sid=len(streams); streams.append(name); wkey=(subj,act,traj); walks.setdefault(wkey,len(walks))
        if not fid: continue
        fid=np.array(fid); ts=np.array(ts); P=np.array(pts,float)/1000.0; P[...,0]*=-1; P[...,1]*=-1
        cuts=[]  # interpolate across dropped frames (reproduces the earlier 792 windows)
        for seg in np.split(np.arange(len(fid)),cuts):
            if len(seg)<2: continue
            t0,t1=ts[seg[0]],ts[seg[-1]]; n=int(np.floor((t1-t0)/2.0+1e-9))
            for k in range(n):
                tq=t0+2.0*k+np.arange(40)*0.05
                w=np.stack([[np.interp(tq,ts[seg],P[seg,j,c]) for c in range(3)] for j in range(20)]).transpose(2,0,1)
                X.append(w); meta.append((int(subj),act,traj,sens,sid,walks[wkey]))
    X=np.asarray(X,np.float64); Xh=X-X[:,:,:1,:]
    acts=sorted(set(m[1] for m in meta))
    np.savez(a.out,X_raw=X,X_hip=Xh,y=np.array([m[0] for m in meta],np.int64),
             stream_id=np.array([m[4] for m in meta],np.int64),walk_id=np.array([m[5] for m in meta],np.int64),
             sensor_is_master=np.array([m[3]=='M' for m in meta]),action=np.array([m[1] for m in meta]),trajectory=np.array([m[2] for m in meta]))
    info=dict(windows=len(X),subjects=len(set(m[0] for m in meta)),streams_with_windows=len(set(m[4] for m in meta)),
              walks_with_windows=len(set(m[5] for m in meta)),actions=acts,mapping=mapping,frames_back_facing=f'{nback}/{nall}',
              X_raw_sha256=hashlib.sha256(X.tobytes()).hexdigest())
    print(json.dumps(info)); return info
if __name__=='__main__': main()
