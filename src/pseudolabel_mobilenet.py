"""Local MobileNetV3-Small challenger; no application/model-registry integration."""
from copy import deepcopy
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision.models import mobilenet_v3_small
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode

from src.pseudolabel_experiment import ROOT, REPORT, SEED, IMAGE_SPEC, agreement, digest, save, memory_sample, load_frame

WEIGHTS = ROOT/'cache/mobilenet_v3_small-047dcff4.pth'


def seed_all(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(4)


def device():
    return torch.device('mps' if torch.backends.mps.is_available() else 'cpu')


def network(pretrained=True):
    model = mobilenet_v3_small(weights=None)
    if pretrained:
        if not WEIGHTS.is_file() or not digest(WEIGHTS).startswith('047dcff4'):
            raise ValueError('Official pretrained checkpoint integrity mismatch.')
        model.load_state_dict(torch.load(WEIGHTS, map_location='cpu', weights_only=True))
    model.classifier = nn.Sequential(nn.Linear(576,128),nn.Hardswish(),nn.Dropout(.2),nn.Linear(128,1))
    nn.init.constant_(model.classifier[-1].bias,5.)
    return model


def normalized(array):
    if np.asarray(array).shape!=(224,224,3) or np.asarray(array).dtype!=np.uint8:
        raise ValueError('Expected uint8 224x224 RGB face input.')
    tensor=torch.from_numpy(np.array(array,copy=True)).permute(2,0,1).float()/255.
    return TF.normalize(tensor,IMAGE_SPEC['normalization_mean'],IMAGE_SPEC['normalization_std'])


class Faces(Dataset):
    def __init__(self,frame,augment=False):
        self.frame=frame.reset_index(drop=True); self.augment=augment
        self.images=np.load(ROOT/'cache/face_inputs.npy',mmap_mode='r')
    def __len__(self): return len(self.frame)
    def __getitem__(self,index):
        row=self.frame.iloc[index]; image=normalized(self.images[int(row.image_index)])
        if self.augment:
            if torch.rand(())<.5: image=TF.hflip(image)
            # Small geometry only; normalized zero is the neutral background.
            image=TF.affine(image,float(torch.empty(()).uniform_(-3,3)),
                            [int(torch.randint(-4,5,()).item()),int(torch.randint(-4,5,()).item())],
                            float(torch.empty(()).uniform_(.97,1.03)),[0.,0.],
                            interpolation=InterpolationMode.BILINEAR,fill=0.)
        return image,torch.tensor(float(row.mst_r5),dtype=torch.float32)


def embedding(model,x): return model.avgpool(model.features(x)).flatten(1)


def predict(model,loader,where,head_only=False):
    model.eval(); values=[]
    with torch.inference_mode():
        for x,_ in loader:
            values.extend(model(x.to(where)).flatten().cpu().numpy().tolist())
    return np.asarray(values)


def atomic_torch_save(value,path):
    temp=path.with_suffix(path.suffix+'.tmp'); torch.save(value,temp); temp.replace(path)


def load_model(path,where='cpu'):
    checkpoint=torch.load(path,map_location='cpu',weights_only=False)
    if checkpoint['image_spec']!=IMAGE_SPEC or checkpoint['partition_sha256']!=digest(REPORT/'partitions.csv'):
        raise ValueError('Incompatible image or partition schema.')
    model=network(pretrained=False); model.load_state_dict(checkpoint['model']); return model.to(where).eval()


def train(batch_size=32,head_epochs=8,fine_epochs=8):
    if min(batch_size,head_epochs,fine_epochs)<1: raise ValueError('Positive training limits required.')
    seed_all(); where=device(); frame=load_frame()
    training=frame[frame.split=='train']; validation=frame[frame.split=='val']
    configuration={'batch_size':batch_size,'head_epochs':head_epochs,'fine_epochs':fine_epochs,
                   'seed':SEED,'head_lr':.001,'fine_lr':.00003,'patience':3,'loss':'SmoothL1 beta=0.5',
                   'image_spec':IMAGE_SPEC,'partition_sha256':digest(REPORT/'partitions.csv'),
                   'pretrained_sha256':digest(WEIGHTS),'device':str(where),'weight_mode':'unweighted',
                   'training_augmentation':'horizontal flip; affine +-3 degrees, +-4 px, scale .97..1.03',
                   'batchnorm':'frozen running statistics for both phases',
                   'torch':torch.__version__,'determinism':'seeded; MPS kernels may remain nondeterministic'}
    config_path=REPORT/'mobilenet_config.json'
    if config_path.exists() and json.loads(config_path.read_text())!=configuration:
        raise ValueError('Resume configuration changed.')
    save(config_path,configuration)
    model=network().to(where); original=deepcopy(model.state_dict()); optimizer=torch.optim.AdamW(model.classifier.parameters(),lr=.001)
    criterion=nn.SmoothL1Loss(beta=.5); smoke_loader=DataLoader(Faces(training.iloc[:min(128,len(training))],True),batch_size=batch_size,shuffle=False)
    started=perf_counter(); model.eval(); model.classifier.train()
    for x,y in smoke_loader:
        optimizer.zero_grad(); loss=criterion(model(x.to(where)).flatten(),y.to(where))
        if not torch.isfinite(loss): raise ValueError('Nonfinite smoke loss.')
        loss.backward(); optimizer.step()
    model.load_state_dict(original)
    save(REPORT/'mobilenet_smoke.json',{'passed':True,'training_rows':min(128,len(training)),
         'seconds':perf_counter()-started,'device':str(where),'not_evaluation_accuracy':True})
    print('MobileNet smoke passed on',where,flush=True)
    # Freeze the backbone and cache deterministic embeddings once. Both flip
    # orientations are available to the head without recolouring any pixels.
    feature_cache=ROOT/'cache/mobilenet_embeddings.npy'; embed_started=perf_counter()
    if not feature_cache.exists():
        outputs=np.lib.format.open_memmap(feature_cache.with_suffix('.partial.npy'),mode='w+',dtype=np.float32,shape=(len(frame),2,576))
        loader=DataLoader(Faces(frame),batch_size=batch_size,shuffle=False)
        model.eval(); offset=0
        with torch.inference_mode():
            for x,_ in loader:
                x=x.to(where); n=len(x)
                outputs[offset:offset+n,0]=embedding(model,x).cpu().numpy()
                outputs[offset:offset+n,1]=embedding(model,torch.flip(x,[-1])).cpu().numpy(); offset+=n
        outputs.flush(); del outputs
        feature_cache.with_suffix('.partial.npy').replace(feature_cache)
    features=np.load(feature_cache,mmap_mode='r')
    train_features=np.array(features[training.image_index.to_numpy()]); val_features=np.array(features[validation.image_index.to_numpy(),0])
    save(REPORT/'mobilenet_embedding_cache.json',{'seconds_this_run':perf_counter()-embed_started,'rows':len(frame),
         'note':'No labels or fitting used for held-out image embedding; test prediction remains sealed.'})
    head_val=DataLoader(TensorDataset(torch.from_numpy(val_features),torch.from_numpy(validation.mst_r5.to_numpy(np.float32))),batch_size=batch_size)
    image_val=DataLoader(Faces(validation),batch_size=batch_size)
    checkpoint=ROOT/'mobilenet_last.pt'; best_path=ROOT/'mobilenet_best.pt'
    state={'phase':'head','epoch':0,'best_mae':1e30,'bad_epochs':0,'history':[],'total_train_seconds':0.}
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location='cpu',weights_only=False)
        if state['configuration']!=configuration: raise ValueError('Checkpoint configuration mismatch.')
        model.load_state_dict(state['model']); torch.set_rng_state(state['rng'])
        random.setstate(state['python_rng']); np.random.set_state(state['numpy_rng'])
        if where.type=='mps' and state.get('mps_rng') is not None: torch.mps.set_rng_state(state['mps_rng'])
        # The atomic last checkpoint is authoritative after an interrupted
        # best-file write. New checkpoints retain the best parameters as well
        # as current parameters; existing completed ML-6 files stay unchanged.
        if state.get('best_model') is not None:
            atomic_torch_save({'model':state['best_model'],'image_spec':IMAGE_SPEC,
                'partition_sha256':configuration['partition_sha256'],'configuration':configuration},best_path)
    if state.get('complete'): print('MobileNet training already complete',flush=True); return
    for phase,epochs in [('head',head_epochs),('fine',fine_epochs)]:
        if phase=='head' and state['phase']=='fine': continue
        resumed=state['phase']==phase and state['epoch']>0
        for p in model.parameters(): p.requires_grad=False
        for p in model.classifier.parameters(): p.requires_grad=True
        if phase=='fine':
            if not resumed and best_path.exists(): model.load_state_dict(torch.load(best_path,map_location='cpu',weights_only=False)['model'])
            for p in model.features[-3:].parameters(): p.requires_grad=True
        optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.001 if phase=='head' else .00003,weight_decay=.0001)
        if resumed: optimizer.load_state_dict(state['optimizer'])
        start_epoch=state['epoch'] if resumed else 0
        if not resumed: state.update(phase=phase,epoch=0,bad_epochs=0)
        if state['bad_epochs']>=3: continue
        with memory_sample() as memory:
            for epoch in range(start_epoch,epochs):
                started=perf_counter(); model.eval(); model.classifier.train()
                # Keep pretrained BatchNorm stable; later convolutional weights
                # still receive gradients in the fine-tuning phase.
                if phase=='head':
                    orientations=np.random.default_rng(SEED+epoch).integers(0,2,len(training))
                    x=train_features[np.arange(len(training)),orientations]
                    dataset=TensorDataset(torch.from_numpy(x),torch.from_numpy(training.mst_r5.to_numpy(np.float32)))
                else: dataset=Faces(training,True)
                generator=torch.Generator().manual_seed(SEED+epoch+(100 if phase=='fine' else 0))
                loader=DataLoader(dataset,batch_size=batch_size,shuffle=True,generator=generator,num_workers=0)
                total=0.; count=0
                for x,y in loader:
                    optimizer.zero_grad(); x,y=x.to(where),y.to(where)
                    pred=(model.classifier(x) if phase=='head' else model(x)).flatten()
                    loss=criterion(pred,y)
                    if not torch.isfinite(loss): raise ValueError('Nonfinite training loss.')
                    loss.backward(); torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],5.)
                    optimizer.step(); total+=float(loss.detach().cpu())*len(y); count+=len(y)
                predictions=predict(model.classifier if phase=='head' else model,head_val if phase=='head' else image_val,where)
                score=agreement(validation.mst_r5,predictions); improved=score['continuous_mae'] < state['best_mae']-1e-5
                state['bad_epochs']=0 if improved else state['bad_epochs']+1
                if improved: state['best_mae']=score['continuous_mae']
                duration=perf_counter()-started; state['total_train_seconds']+=duration
                state['history'].append({'phase':phase,'epoch':epoch+1,'loss':total/count,'validation':score,'seconds':duration})
                state.update(phase=phase,epoch=epoch+1,model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                             optimizer=optimizer.state_dict(),configuration=configuration,image_spec=IMAGE_SPEC,
                             partition_sha256=configuration['partition_sha256'],rng=torch.get_rng_state(),
                             python_rng=random.getstate(),numpy_rng=np.random.get_state())
                state['mps_rng']=torch.mps.get_rng_state() if where.type=='mps' else None
                if improved: state['best_model']=deepcopy(state['model'])
                atomic_torch_save(state,checkpoint)
                if improved:
                    atomic_torch_save({key:state[key] for key in ('model','image_spec','partition_sha256','configuration')},best_path)
                save(REPORT/'mobilenet_history.json',state['history'])
                print(f"MobileNet {phase} epoch {epoch+1}: validation MAE={score['continuous_mae']:.4f}, seconds={duration:.1f}",flush=True)
                if state['bad_epochs']>=3: break
        state[phase+'_memory']=memory
        if phase=='head': state.update(phase='fine',epoch=0,bad_epochs=0)
    state['complete']=True; atomic_torch_save(state,checkpoint)
    best=load_model(best_path,where)
    score=agreement(validation.mst_r5,predict(best,image_val,where))
    save(REPORT/'mobilenet_selected.json',{'name':'mobilenet_small','family':'mobilenet_small','validation':score,
         'train_seconds':state['total_train_seconds'],'embedding_seconds':json.loads((REPORT/'mobilenet_embedding_cache.json').read_text())['seconds_this_run'],
         'model_bytes':best_path.stat().st_size,'device':str(where),
         'head_memory':state.get('head_memory'),'fine_memory':state.get('fine_memory')})
