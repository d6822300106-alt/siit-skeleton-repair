"""Original global quality statistics; repair masks remain TRAIN-only per fold."""
import hashlib, json, os
from pathlib import Path
import numpy as np
from feeders.feeder_siit import mmap_uncompressed_npz_member
EDGES=[(0,1),(1,2),(3,2),(4,2),(5,4),(6,5),(7,6),(8,2),(9,8),(10,9),(11,10),(12,0),(13,12),(14,13),(15,14),(16,0),(17,16),(18,17),(19,18)]

def digest_arrays(indices,masks):
    h=hashlib.sha256(); h.update(np.asarray(indices,dtype='<i8').tobytes());h.update(np.asarray(masks,dtype=bool).tobytes());return h.hexdigest()

def prepare(data_path,split_paths,cache,expected_fold9,scratch="/content/hypergcn_quality_work"):
    cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
    paths=[cache/f'fold_{i}_masks.npz' for i in range(10)]
    marker=cache/'COMPLETE.json'
    if marker.exists() and all(p.exists() for p in paths):
        check=json.loads(marker.read_text())
        if check['reference_fold9_mask_digest'] != expected_fold9: raise RuntimeError('Quality cache provenance mismatch')
        for path, report in zip(paths, check['folds']):
            with np.load(path) as a:
                assert digest_arrays(a['sample_indices'],a['bad_masks']) == report['mask_digest'], 'Damaged mask cache'
        print('Quality masks already prepared; reusing.',flush=True);return paths
    raw=mmap_uncompressed_npz_member(str(data_path),'X_raw');N,T,V,C=raw.shape
    assert (T,V,C)==(40,20,3)
    local=Path(scratch);local.mkdir(parents=True,exist_ok=True)
    arrays=[np.memmap(local/f'{name}.f32',mode='w+',dtype='f4',shape=(N,T,V)) for name in ['velocity','jerk','bone']]
    vel,jerk,bone=arrays;vel[:]=np.nan;jerk[:]=np.nan
    dt=1/20.
    for lo in range(0,N,512):
        hi=min(lo+512,N);x=np.asarray(raw[lo:hi],dtype=np.float32);rel=x-x[:,:,0:1]
        vel[lo:hi,1:]=np.linalg.norm(np.diff(rel,axis=1),axis=-1)/dt
        aa=np.diff(rel,n=2,axis=1)/(dt*dt)
        jerk[lo:hi,2:-1]=np.linalg.norm(np.diff(aa,axis=1),axis=-1)/dt
        lengths=np.stack([np.linalg.norm(x[:,:,u]-x[:,:,v],axis=-1) for u,v in EDGES],axis=-1)
        med=np.median(lengths,axis=1,keepdims=True);dev=np.abs(lengths-med)/(med+1e-12)
        bd=np.zeros((hi-lo,T,V),np.float32)
        for e,(u,v) in enumerate(EDGES):
            bd[:,:,u]=np.maximum(bd[:,:,u],dev[:,:,e]);bd[:,:,v]=np.maximum(bd[:,:,v],dev[:,:,e])
        bone[lo:hi]=bd
    def stats(metric):
        median=np.empty(V);mad=np.empty(V)
        for j in range(V):
            values=np.asarray(metric[...,j]).ravel();values=values[np.isfinite(values)]
            median[j]=np.median(values);mad[j]=np.median(np.abs(values-median[j]))
        return median,mad
    vm,vmd=stats(vel);jm,jmd=stats(jerk)
    all_masks=np.empty((N,T,V),bool)
    for lo in range(0,N,512):
        hi=min(lo+512,N)
        zv=.6745*(vel[lo:hi]-vm)/(vmd+1e-12);zj=.6745*(jerk[lo:hi]-jm)/(jmd+1e-12)
        all_masks[lo:hi]=((zv>5).astype('u1')+(bone[lo:hi]>.2)+(zj>5))>=2
    counts=all_masks.sum((1,2));report=[]
    for i,split_path in enumerate(split_paths):
        with np.load(split_path) as split: train=split['train_idx']
        selected=np.sort(train[counts[train]/(T*V)>.05]).astype(np.int64)
        masks=all_masks[selected]
        assert np.isin(selected,train).all()
        digest=digest_arrays(selected,masks)
        if i==9 and digest!=expected_fold9:
            raise RuntimeError('Regenerated Fold 9 masks differ from frozen experiment; training stopped.')
        with open(str(paths[i])+'.tmp','wb') as f: np.savez_compressed(f,sample_indices=selected,bad_masks=masks)
        os.replace(str(paths[i])+'.tmp',paths[i])
        report.append(dict(fold=i,selected_windows=len(selected),flagged_points=int(masks.sum()),mask_digest=digest))
        print('Quality prepared:',report[-1],flush=True)
    marker.write_text(json.dumps(dict(statistics_scope='all_67399_windows_global_legacy',reference_fold9_mask_digest=expected_fold9,
        velocity_median=vm.tolist(),velocity_mad=vmd.tolist(),jerk_median=jm.tolist(),jerk_mad=jmd.tolist(),folds=report),indent=2))
    return paths
