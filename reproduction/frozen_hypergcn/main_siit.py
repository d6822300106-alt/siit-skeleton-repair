#!/usr/bin/env python3
"""SIIT-CN-B trainer for an unchanged Hyper-GCN backbone.

Training is fold-local closed-set classification. Validation and test are
unseen-identity component-template retrieval, so this intentionally does not
reuse the classification evaluator in main.py.
"""
import argparse
import csv
import importlib
import json
import os
import random
import shutil
import time

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from evaluation.siit_retrieval import evaluate_component_retrieval


class DivergenceLoss(nn.Module):
    """Unchanged Hyper-GCN divergence loss from main.py."""
    def forward(self, representations):
        loss = 0.0
        for value in representations:
            vertices = value.size(0)
            norm = torch.norm(value, dim=-1, keepdim=True, p=2)
            cosine = (value @ value.T) / (norm @ norm.T + 1e-8)
            loss = loss + (torch.relu(cosine).sum() - vertices) / (
                vertices * (vertices - 1))
        return loss / len(representations)


def import_class(path):
    module_name, class_name = path.rsplit('.', 1)
    return getattr(importlib.import_module(module_name), class_name)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Match the official main.py. The seed is fixed, while cuDNN may select its
    # fastest algorithm for the fixed SIIT input shape.
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def worker_seed(worker_id):
    del worker_id
    seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(seed)
    random.seed(seed)


def load_config(path):
    with open(path, 'r', encoding='utf-8') as handle:
        return yaml.safe_load(handle)


def learning_rate(config, global_step):
    """Step-based schedule scaled from the reproduced NW-UCLA update budget."""
    warmup = int(config.get('warmup_steps', 0))
    if warmup and global_step < warmup:
        return config['base_lr'] * (global_step + 1) / warmup
    decays = sum(global_step >= boundary
                 for boundary in config.get('lr_decay_steps', []))
    return config['base_lr'] * config.get('lr_decay_rate', 0.1) ** decays


def build_model(model_class, model_args):
    """Build a model with an exact shared-parameter initialization control.

    The reference original is constructed first under the configured seed.
    Every same-name/same-shape tensor is then copied into CS-Only.  This keeps
    the original initialization path untouched while guaranteeing an exact
    shared-parameter control without retaining topology-only parameters.
    """
    construction_args = dict(model_args)
    reference_hyper_joints = construction_args.pop(
        'global_reference_hyper_joints', 3)
    rg_mode = construction_args.get('djsf_fusion_mode')
    controlled = (
        construction_args.get('hypergc_mode', 'original') == 'cs_only' or
        construction_args.get('virtual_mode', 'global') == 'regional' or
        (rg_mode is not None and rg_mode != 'joint_global'))
    if not controlled:
        return model_class(**construction_args), None

    original_args = dict(construction_args)
    if rg_mode is not None:
        original_args['djsf_fusion_mode'] = 'joint_global'
    else:
        original_args['hypergc_mode'] = 'original'
        original_args['use_physical'] = True
        original_args['use_virtual'] = True
        original_args['use_adaptive_hypergraph'] = True
        original_args['virtual_mode'] = 'global'
        original_args['regional_config'] = None
        original_args['regional_query_dim'] = None
        original_args['hyper_joints'] = reference_hyper_joints
    reference = model_class(**original_args)
    model = model_class(**construction_args)

    reference_state = reference.state_dict()
    model_state = model.state_dict()
    shared = {
        name: reference_state[name]
        for name, value in model_state.items()
        if name in reference_state and reference_state[name].shape == value.shape
    }
    model.load_state_dict(shared, strict=False)
    max_difference = max(
        (model.state_dict()[name] - reference_state[name]).abs().max().item()
        for name in shared
    )
    audit = {'shared_tensor_count': len(shared),
             'max_abs_difference': max_difference}
    return model, audit


class Runner:
    def __init__(self, config, device, num_epoch=None, num_worker=None):
        self.config = config
        self.device = torch.device(device)
        self.work_dir = os.path.abspath(config['work_dir'])
        os.makedirs(self.work_dir, exist_ok=True)
        self.num_epoch = int(num_epoch or config['num_epoch'])
        self.num_worker = (int(num_worker) if num_worker is not None else
                           int(config.get('num_worker', 0)))
        seed_everything(int(config['seed']))

        feeder = import_class(config['feeder'])
        self.train_set = feeder(**config['train_feeder_args'])
        self.val_set = feeder(**config['val_feeder_args'])
        self.test_set = feeder(**config['test_feeder_args'])
        generator = torch.Generator().manual_seed(int(config['seed']))
        common = dict(num_workers=self.num_worker, pin_memory=True,
                      worker_init_fn=worker_seed,
                      persistent_workers=self.num_worker > 0)
        self.train_loader = DataLoader(
            self.train_set, batch_size=config['batch_size'], shuffle=True,
            drop_last=True, generator=generator, **common)
        self.val_loader = DataLoader(
            self.val_set, batch_size=config['test_batch_size'], shuffle=False,
            drop_last=False, **common)
        self.test_loader = DataLoader(
            self.test_set, batch_size=config['test_batch_size'], shuffle=False,
            drop_last=False, **common)

        model_class = import_class(config['model'])
        self.model, self.shared_init_audit = build_model(
            model_class, config['model_args'])
        self.model = self.model.to(self.device)
        if self.shared_init_audit is not None:
            print('Controlled shared-init audit: ' +
                  json.dumps(self.shared_init_audit), flush=True)
        self.ce = nn.CrossEntropyLoss(label_smoothing=0.1)
        self.divergence = DivergenceLoss()
        auto_divergence = any(
            module.hyper_joint is not None
            for module in self.model.modules()
            if hasattr(module, 'hyper_joint'))
        self.use_divergence = bool(config.get('use_divergence',
                                              auto_divergence))
        if config['optimizer'] != 'SGD':
            raise ValueError('Only the official SGD path is enabled')
        optimizer_parameters = self.model.parameters()
        qk_weight_decay = config.get('regional_qk_weight_decay')
        if qk_weight_decay is not None:
            qk_names = ('regional_query', 'key_projection.')
            regular, regional_qk = [], []
            for name, parameter in self.model.named_parameters():
                (regional_qk if any(key in name for key in qk_names)
                 else regular).append(parameter)
            if not regional_qk:
                raise ValueError('regional_qk_weight_decay set but no RVJ Q/K parameters found')
            optimizer_parameters = [
                {'params': regular,
                 'weight_decay': config['weight_decay']},
                {'params': regional_qk,
                 'weight_decay': float(qk_weight_decay)},
            ]
            print('Optimizer RVJ Q/K audit: {} tensors, weight_decay={}'.format(
                len(regional_qk), qk_weight_decay), flush=True)
        self.optimizer = torch.optim.SGD(
            optimizer_parameters, lr=config['base_lr'], momentum=0.9,
            nesterov=bool(config.get('nesterov', True)),
            weight_decay=config['weight_decay'])
        self.best_rank1 = -1.0
        self.best_epoch = -1
        self.global_step = 0
        self.total_steps = int(config.get(
            'total_steps', self.num_epoch * len(self.train_loader)))
        self.history_path = os.path.join(self.work_dir, 'metrics.csv')
        with open(self.history_path, 'w', newline='', encoding='utf-8') as handle:
            csv.writer(handle).writerow([
                'epoch', 'lr', 'train_loss', 'train_accuracy',
                'val_rank1', 'val_rank5', 'val_mAP'])
        with open(os.path.join(self.work_dir, 'resolved_config.yaml'), 'w',
                  encoding='utf-8') as handle:
            yaml.safe_dump(config, handle, sort_keys=False)

    def train_epoch(self, epoch, max_batches=None):
        self.model.train()
        lr = learning_rate(self.config, self.global_step)
        total_loss = total_correct = total_samples = 0
        progress = tqdm(self.train_loader, desc='Train {:03d}'.format(epoch + 1),
                        unit='batch', dynamic_ncols=True)
        for batch_index, (data, label, _) in enumerate(progress):
            if self.global_step >= self.total_steps:
                break
            lr = learning_rate(self.config, self.global_step)
            for group in self.optimizer.param_groups:
                group['lr'] = lr
            data = data.float().to(self.device, non_blocking=True)
            label = label.long().to(self.device, non_blocking=True)
            self.optimizer.zero_grad(set_to_none=True)
            logits, hyper = self.model(data)
            loss = self.ce(logits, label)
            if self.use_divergence:
                active_hyper = [value for value in hyper if value is not None]
                loss = loss + self.divergence(active_hyper)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite training loss')
            loss.backward()
            if not all(torch.isfinite(p.grad).all() for p in self.model.parameters()
                       if p.grad is not None):
                raise RuntimeError('Non-finite gradient')
            self.optimizer.step()
            self.global_step += 1
            size = len(label)
            total_loss += loss.item() * size
            total_correct += (logits.argmax(1) == label).sum().item()
            total_samples += size
            progress.set_postfix(
                loss='{:.4f}'.format(total_loss / total_samples),
                acc='{:.2%}'.format(total_correct / total_samples),
                lr='{:.3g}'.format(lr))
            if max_batches and batch_index + 1 >= max_batches:
                break
        return lr, total_loss / total_samples, total_correct / total_samples

    def evaluate(self, loader):
        self.model.eval()
        embeddings, subjects, components = [], [], []
        captured = []
        hook = self.model.fc.register_forward_pre_hook(
            lambda module, inputs: captured.append(inputs[0].detach().cpu()))
        with torch.no_grad():
            progress = tqdm(loader, desc='Retrieval', unit='batch',
                            dynamic_ncols=True)
            for data, _, metadata in progress:
                self.model(data.float().to(self.device, non_blocking=True))
                embeddings.append(captured.pop(0).numpy())
                subjects.append(metadata[:, 1].numpy())
                components.append(metadata[:, 2].numpy())
        hook.remove()
        return evaluate_component_retrieval(
            np.concatenate(embeddings), np.concatenate(subjects),
            np.concatenate(components))

    def checkpoint(self, path, epoch, metrics):
        torch.save({
            'epoch': epoch,
            'global_step': self.global_step,
            'model': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'metrics': metrics,
            'config': self.config,
        }, path)

    def load_weights(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        state = checkpoint.get('model', checkpoint)
        # Early P/V/A ablation checkpoints briefly persisted deterministic
        # masks.  They are now reconstructed and are not model parameters.
        state = {name: value for name, value in state.items()
                 if not (name.endswith('.physical_mask') or
                         name.endswith('.virtual_mask'))}
        self.model.load_state_dict(state)
        self.global_step = int(checkpoint.get('global_step', 0))
        return checkpoint

    def fit(self, eval_interval=1):
        started = time.time()
        for epoch in range(self.num_epoch):
            lr, loss, accuracy = self.train_epoch(epoch)
            metrics = {'rank1': np.nan, 'rank5': np.nan, 'mAP': np.nan}
            if (epoch + 1) % eval_interval == 0 or epoch + 1 == self.num_epoch:
                metrics = self.evaluate(self.val_loader)
                if metrics['rank1'] > self.best_rank1:
                    self.best_rank1 = metrics['rank1']
                    self.best_epoch = epoch + 1
                    self.checkpoint(os.path.join(self.work_dir, 'best.pt'),
                                    epoch + 1, metrics)
            self.checkpoint(os.path.join(self.work_dir, 'last.pt'), epoch + 1,
                            metrics)
            with open(self.history_path, 'a', newline='', encoding='utf-8') as handle:
                csv.writer(handle).writerow([
                    epoch + 1, lr, loss, accuracy, metrics['rank1'],
                    metrics['rank5'], metrics['mAP']])
            print('Epoch {:03d}/{:03d} lr={:.6g} loss={:.5f} acc={:.2%} '
                  'val R1={:.2%} R5={:.2%} mAP={:.2%}'.format(
                      epoch + 1, self.num_epoch, lr, loss, accuracy,
                      metrics['rank1'], metrics['rank5'], metrics['mAP']),
                  flush=True)
            if self.global_step >= self.total_steps:
                break
        self.load_weights(os.path.join(self.work_dir, 'best.pt'))
        test = self.evaluate(self.test_loader)
        summary = {
            'best_epoch': self.best_epoch,
            'best_val_rank1': self.best_rank1,
            'test_eval_main': test,
            'elapsed_seconds': time.time() - started,
        }
        with open(os.path.join(self.work_dir, 'result.json'), 'w',
                  encoding='utf-8') as handle:
            json.dump(summary, handle, indent=2)
        print('FINAL ' + json.dumps(summary), flush=True)

    def dry_run(self):
        lr, loss, accuracy = self.train_epoch(0, max_batches=1)
        print('dry-run train batch: lr={} loss={:.6f} accuracy={:.2%}'.format(
            lr, loss, accuracy))
        print('train/val/test windows: {}/{}/{}'.format(
            len(self.train_set), len(self.val_set), len(self.test_set)))
        print('divergence loss used: {}'.format(self.use_divergence))
        print('main_siit.py dry-run: PASS')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--phase', choices=('train', 'test', 'dry-run'),
                        default='train')
    parser.add_argument('--weights')
    parser.add_argument('--data-path', help='Override master data path for all splits')
    parser.add_argument('--num-epoch', type=int)
    parser.add_argument('--num-worker', type=int)
    parser.add_argument('--eval-interval', type=int, default=1)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.data_path:
        for key in ('train_feeder_args', 'val_feeder_args', 'test_feeder_args'):
            config[key]['data_path'] = args.data_path
    runner = Runner(config, args.device, args.num_epoch, args.num_worker)
    if args.phase == 'dry-run':
        runner.dry_run()
    elif args.phase == 'test':
        if not args.weights:
            raise ValueError('--weights is required for test')
        checkpoint = runner.load_weights(args.weights)
        print(json.dumps({'checkpoint_epoch': checkpoint.get('epoch'),
                          'test_eval_main': runner.evaluate(runner.test_loader)},
                         indent=2))
    else:
        runner.fit(eval_interval=args.eval_interval)


if __name__ == '__main__':
    main()
