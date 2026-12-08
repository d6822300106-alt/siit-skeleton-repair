"""Epoch-boundary resume adapter; original forward/loss/SGD/evaluator unchanged."""
import argparse, copy, csv, hashlib, json, os, random, shutil, tempfile, time
from pathlib import Path
import numpy as np
import torch
import main_siit as original


def signature(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def atomic_json(value, path):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2))
    os.replace(tmp, path)


class ResumeLoader:
    """Avoid consuming an extra loader base-seed after worker recreation.

    The supplied SIIT feeders have no stochastic transforms. Persistent worker
    recreation therefore only needs sampler and parent RNG preservation.
    """
    def __init__(self, loader):
        self.loader = loader
        self.recreated = False
        self.used = False
    def __len__(self):
        return len(self.loader)
    def __iter__(self):
        old = self.loader.generator
        if self.recreated and self.loader.persistent_workers:
            # RandomSampler retains its original generator. Only the otherwise
            # extra worker base-seed consumes this disposable generator.
            disposable = torch.Generator()
            disposable.set_state(old.get_state() if old is not None else torch.get_rng_state())
            self.loader.generator = disposable
        try:
            iterator = iter(self.loader)
        finally:
            self.loader.generator = old
        self.recreated = False
        self.used = True
        return iterator


class Runner(original.Runner):
    def __init__(self, config, device='cuda:0'):
        # Original constructor initializes metrics.csv; isolate those writes.
        with tempfile.TemporaryDirectory() as tmp:
            init_config = copy.deepcopy(config)
            init_config['work_dir'] = tmp
            super().__init__(init_config, device)
        self.config = config
        self.work_dir = config['work_dir']
        Path(self.work_dir).mkdir(parents=True, exist_ok=True)
        self.history_path = str(Path(self.work_dir)/'metrics.csv')
        self.train_loader = ResumeLoader(self.train_loader)
        self.val_loader = ResumeLoader(self.val_loader)
        self.test_loader = ResumeLoader(self.test_loader)
        self.history = []
        self.best_model = None
        self.completed = 0
        self.elapsed = 0.0
        self.environment = dict(torch=torch.__version__, cuda=torch.version.cuda,
                                gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu')
        self.restored_from_previous = False
        self.restore()
        if self.completed == 0 and not (Path(self.work_dir)/'last.pt').exists():
            self.save()

    def state(self):
        return dict(format_version=1, config=self.config, signature=signature(self.config),
                    model=self.model.state_dict(), optimizer=self.optimizer.state_dict(),
                    global_step=self.global_step, completed_epochs=self.completed,
                    best_rank1=self.best_rank1, best_epoch=self.best_epoch,
                    best_model=self.best_model, history=self.history, elapsed=self.elapsed,
                    rng=dict(python=random.getstate(), numpy=np.random.get_state(),
                             torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []),
                    sampler_rng=self.train_loader.loader.generator.get_state(),
                    loaders_used=[self.train_loader.used,self.val_loader.used,self.test_loader.used],
                    environment=self.environment)

    def save(self):
        root = Path(self.work_dir)
        # Write locally, copy to temporary Drive file, then publish. A second
        # complete generation remains available if the latest file is damaged.
        with tempfile.NamedTemporaryFile(suffix='.pt') as local:
            torch.save(self.state(), local.name)
            shutil.copyfile(local.name, root/'last.pt.tmp')
        # Verify persisted payload before replacing the last known good copy.
        verified = torch.load(root/'last.pt.tmp', map_location='cpu', weights_only=False)
        assert verified['completed_epochs'] == self.completed
        del verified
        if (root/'last.pt').exists() and not self.restored_from_previous:
            shutil.copyfile(root/'last.pt', root/'previous.pt.tmp')
            os.replace(root/'previous.pt.tmp', root/'previous.pt')
        os.replace(root/'last.pt.tmp', root/'last.pt')
        self.restored_from_previous = False
        self.write_history()
        print(f'  saved last.pt: epoch {self.completed:03d}, step {self.global_step}; RNG + optimizer + best model saved', flush=True)

    def restore(self):
        root = Path(self.work_dir)
        candidates = [root/'last.pt', root/'previous.pt']
        existing = [p for p in candidates if p.exists()]
        for path in existing:
            try:
                ck = torch.load(path, map_location='cpu', weights_only=False)
            except Exception as exc:
                print(f'Cannot read {path.name}: {exc}', flush=True)
                continue
            if ck['signature'] != signature(self.config):
                raise RuntimeError('Configuration differs from checkpoint; refusing to mix experiments.')
            self.restored_from_previous = path.name == 'previous.pt'
            self.model.load_state_dict(ck['model'])
            self.optimizer.load_state_dict(ck['optimizer'])
            self.global_step = ck['global_step']
            self.completed = ck['completed_epochs']
            self.best_rank1, self.best_epoch = ck['best_rank1'], ck['best_epoch']
            self.best_model = ck['best_model']
            self.history, self.elapsed = ck['history'], ck['elapsed']
            for loader, used in zip([self.train_loader,self.val_loader,self.test_loader],ck['loaders_used']):
                loader.used = used
                loader.recreated = used
            self.train_loader.loader.generator.set_state(ck['sampler_rng'])
            random.setstate(ck['rng']['python']); np.random.set_state(ck['rng']['numpy'])
            torch.set_rng_state(ck['rng']['torch'])
            if torch.cuda.is_available(): torch.cuda.set_rng_state_all(ck['rng']['cuda'])
            if ck['environment'] != self.environment:
                print('Environment changed:', ck['environment'], '->', self.environment, flush=True)
            print(f'RESUME epoch {self.completed+1}; step {self.global_step}; RNG restored', flush=True)
            self.write_history()
            return
        if existing:
            raise RuntimeError('Both saved checkpoints are unreadable. Refusing silent restart.')

    def write_history(self):
        tmp = self.history_path + '.tmp'
        with open(tmp,'w',newline='') as f:
            writer=csv.writer(f)
            writer.writerow(['epoch','lr','train_loss','train_accuracy','val_rank1','val_rank5','val_mAP'])
            writer.writerows(self.history)
        os.replace(tmp,self.history_path)

    def fit(self):
        root=Path(self.work_dir)
        atomic_json(self.config,root/'resolved_config.json')
        for epoch in range(self.completed,self.num_epoch):
            started=time.time()
            lr,loss,accuracy=self.train_epoch(epoch)
            metrics=self.evaluate(self.val_loader)
            if metrics['rank1'] > self.best_rank1:
                self.best_rank1=metrics['rank1']; self.best_epoch=epoch+1
                self.best_model={k:v.detach().cpu().clone() for k,v in self.model.state_dict().items()}
            self.completed=epoch+1
            self.elapsed += time.time()-started
            self.history.append([self.completed,lr,loss,accuracy,metrics['rank1'],metrics['rank5'],metrics['mAP']])
            self.save()
            print(f'Epoch {self.completed:03d}/{self.num_epoch} | lr={lr:.6g} | train loss={loss:.5f} | train acc={accuracy:.2%} | val R1={metrics["rank1"]:.2%} | val R5={metrics["rank5"]:.2%} | val mAP={metrics["mAP"]:.2%}',flush=True)
            if self.global_step >= self.total_steps: break
        self.model.load_state_dict(self.best_model)
        test=self.evaluate(self.test_loader)
        torch.save(dict(model=self.best_model,epoch=self.best_epoch,config=self.config),root/'best.pt.tmp')
        os.replace(root/'best.pt.tmp',root/'best.pt')
        summary=dict(model='hypergcn',seed=self.config['seed'],fold=self.config['fold'],condition=self.config['condition'],
                     best_epoch=self.best_epoch,best_val_rank1=self.best_rank1,test_eval_main=test,
                     epochs_completed=self.completed,global_step=self.global_step,elapsed_seconds=self.elapsed,
                     status='completed',config_signature=signature(self.config),resume_support='epoch_boundary_full_rng')
        atomic_json(summary,root/'result.json')
        print('FINAL '+json.dumps(summary),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);a=ap.parse_args()
    config=json.loads(Path(a.config).read_text())
    target=Path(config['work_dir'])/'result.json'
    if target.exists():
        result=json.loads(target.read_text())
        if result.get('status')=='completed' and result.get('config_signature')==signature(config):
            print('SKIP completed:',target,flush=True)
        else: raise RuntimeError('Existing result does not match this configuration.')
    else: Runner(config).fit()
