"""Abrupt-process resume test of the real ML-6 loop on artificial fixtures only."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


def worker(root, interrupt=None):
    import pandas as pd
    import torch
    from src import pseudolabel_mobilenet as deep
    root=Path(root); deep.ROOT=root/'models'; deep.REPORT=root/'reports'
    deep.WEIGHTS=root/'artificial-initialization.bin'
    original_network=deep.network; original_seed=deep.seed_all
    deep.network=lambda pretrained=True: original_network(pretrained=False)
    deep.device=lambda: torch.device('cpu')
    def seed(seed=deep.SEED):
        original_seed(seed); torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    deep.seed_all=seed
    frame=pd.DataFrame({'split':['train','train','val','val','test','test'],
                        'mst_r5':[3.,7.,4.,6.,2.,8.],'image_index':range(6)})
    deep.load_frame=lambda: frame
    original_save=deep.atomic_torch_save
    def checkpoint(value,path):
        original_save(value,path)
        if interrupt and path.name=='mobilenet_last.pt' and value['phase']==interrupt and value['epoch']==1 and not value.get('complete'):
            # Crash exactly between atomic "last" and separate "best" writes.
            os._exit(73)
    deep.atomic_torch_save=checkpoint
    deep.train(batch_size=2,head_epochs=3,fine_epochs=2)


def initialize(root):
    root=Path(root); (root/'models/cache').mkdir(parents=True); (root/'reports').mkdir()
    rng=np.random.default_rng(712)
    np.save(root/'models/cache/face_inputs.npy',rng.integers(40,210,(6,224,224,3),dtype=np.uint8))
    (root/'reports/partitions.csv').write_text('ARTIFICIAL fixtures only; no participant or skin-image data\n')
    (root/'artificial-initialization.bin').write_bytes(b'ARTIFICIAL random initialization; NOT ImageNet weights')


def run(output=None):
    """No files from real experiments are opened, modified or trained here."""
    import torch
    from src.pseudolabel_experiment import save
    env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1',
         'MPLCONFIGDIR':'/private/tmp/matchme-mpl'}
    with tempfile.TemporaryDirectory(prefix='matchme-ml7-artificial-') as temporary:
        root=Path(temporary); baseline=root/'uninterrupted'; initialize(baseline)
        def launch(directory,phase=None):
            command=[sys.executable,'-m','src.checkpoint_reliability','--worker',str(directory)]
            if phase: command+=['--interrupt',phase]
            with (directory/('worker-'+(phase or 'complete')+'.log')).open('w') as log:
                return subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
        if launch(baseline)!=0: raise RuntimeError('Artificial uninterrupted worker failed.')
        expected=torch.load(baseline/'models/mobilenet_last.pt',map_location='cpu',weights_only=False)
        best=torch.load(baseline/'models/mobilenet_best.pt',map_location='cpu',weights_only=False)
        phases=[]
        for phase in ('head','fine'):
            path=root/phase; initialize(path)
            if launch(path,phase)!=73: raise RuntimeError('Expected abrupt interruption did not occur.')
            checkpoint=torch.load(path/'models/mobilenet_last.pt',map_location='cpu',weights_only=False)
            if 'best_model' not in checkpoint or 'optimizer' not in checkpoint: raise AssertionError('Incomplete recovery state.')
            if launch(path)!=0: raise RuntimeError('Artificial resume failed.')
            actual=torch.load(path/'models/mobilenet_last.pt',map_location='cpu',weights_only=False)
            actual_best=torch.load(path/'models/mobilenet_best.pt',map_location='cpu',weights_only=False)
            for key in expected['model']:
                torch.testing.assert_close(actual['model'][key],expected['model'][key],rtol=0,atol=0)
                torch.testing.assert_close(actual_best['model'][key],best['model'][key],rtol=0,atol=0)
            assert actual['best_mae']==expected['best_mae']
            assert len(actual['history'])==len(expected['history'])==5
            for a,b in zip(actual['history'],expected['history']):
                assert (a['phase'],a['epoch'],a['loss'],a['validation'])==(b['phase'],b['epoch'],b['loss'],b['validation'])
            phases.append({'interrupted_phase':phase,'exit_code':73,'resume_completed':True,
                'last_parameters_bit_identical':True,'best_parameters_bit_identical':True,
                'losses_and_validation_history_identical':True,'epochs_completed':5})
        result={'status':'passed','fixture':'ARTIFICIAL random RGB/numerical data; random MobileNet initialization',
                'device':'CPU deterministic, one thread','interruptions':phases,
                'limitations':'Epoch-boundary process interruption only; not MPS bitwise determinism, power loss or mid-batch recovery.',
                'research_models_modified':False,'human_accuracy_measured':False}
    if output: save(output,result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',type=Path); parser.add_argument('--interrupt',choices=['head','fine'])
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.worker: worker(args.worker,args.interrupt)
    else: print(json.dumps(run(args.output),indent=2))
