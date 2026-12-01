"""
Distillation of a Dirichlet path teacher (generate_pairs.py, train_student.py).

The teacher's deterministic sampler (quantile map, argmax at the last step) is a map x_0 -> x_1 from the noise to the
graphs. generate_pairs.py stores, for each generated graph, the teacher's states at a few steps of its trajectory and
the graph x_1. The student is a denoiser trained with the cross-entropy of x_1 given a state G_t and its time t:
    - teacher states: G_t one of the stored states of the trajectory;
    - synthetic states: G_t = T_{x_1}^{0 -> t}(x_0), the conditional quantile path from x_0 towards x_1 (each element
      transported by the quantile map of its class in x_1, utils.noising.quantile_map with a one-hot prediction).
      It is where a student that predicts x_1 exactly takes x_0, with any time grid.
Given x_0 (or a later state of the same trajectory) x_1 is fixed, so a factorized prediction can be exact: a student
that predicts x_1 lands on the same graph with any number of quantile map steps.
"""
import glob
import json
import os

import torch
import yaml
from easydict import EasyDict as edict

from utils.noising import quantile_map, symmetrize_upper

MOLECULES = ('qm9', 'qm9H', 'zinc')

# training settings of checkpoints without them in their metadata (see models.loaders.check_meta)
META_FALLBACK = {'input': 'state', 'time_input': False, 'num_modes': 1, 'training_method': 'denoiser',
                 'schedule': 'cosine', 'schedule_c': 2., 'dirichlet_scale': 3., 'clock_concentration': 1.}


def checkpoint_file(dataset):
    """The checkpoint of a run that models.loaders.load_denoiser loads."""
    return 'best_run_fcd_ema.pt' if dataset in MOLECULES else 'best_run_avg_ema.pt'


def model_config(dataset, model_dir, input=None, dirichlet_scale=None, schedule=None, T=128, sampler='quantile_map',
                 greedy_last_step=True, hyp_selection='sample', temperature=1., lambd=-1., eta=0.,
                 vf_precision='float32', clock_concentration=None):
    """
    config/<dataset>.yaml with the training settings of the checkpoint in model_dir (its metadata), the given
    input / dirichlet_scale / schedule / clock_concentration overriding them (None: those of the checkpoint), and the
    sampling settings.
    config.denoiser_dir = model_dir: Trainer(..., config) loads the checkpoint (work_type 'sample').
    """
    config = edict(yaml.load(open(f'./config/{dataset}.yaml', 'r'), Loader=yaml.FullLoader))
    path = os.path.join(model_dir, checkpoint_file(dataset))
    meta = torch.load(path, map_location='cpu', weights_only=False).get('meta') or {}
    if not meta:
        print(f'WARNING: {path} has no training metadata, assumed: {META_FALLBACK} (except the arguments given)')
    train = {k: meta.get(k, v) for k, v in META_FALLBACK.items()}
    config.dataset, config.work_type, config.denoiser_dir = dataset, 'sample', model_dir
    m = config.model
    m.input = input or train['input']
    m.dirichlet_scale = dirichlet_scale if dirichlet_scale is not None else train['dirichlet_scale']
    m.schedule = schedule or train['schedule']
    m.clock_concentration = (clock_concentration if clock_concentration is not None
                             else float(train['clock_concentration']))
    m.time_input, m.num_modes = train['time_input'], train['num_modes']
    m.training_method, m.schedule_c = train['training_method'], train['schedule_c']
    m.hyp_loss, m.hyp_temperature = 'mixture', 1.       # training of multi-mode denoisers only
    m.T = T
    sp = config.sampling
    sp.id, sp.greedy_last_step = sampler, greedy_last_step
    sp.sampling_method, sp.hyp_selection, sp.temperature = 'denoiser', hyp_selection, temperature
    sp.lambd, sp.eta, sp.vf_precision, sp.fast_eval = lambd, eta, vf_precision, False
    config.log.pgd = False
    return config


# ---------------------------------------------------------------------------------------------------------- pairs

class PairData:
    """
    The pairs of a generate_pairs.py directory, read one shard at a time.

    Selection of the graphs (flags.pt): NaN graphs are always left out; invalid graphs (molecules: not valid without
    correction) are kept ('keep'), left out ('drop') or kept with the valency-corrected graph as target ('correct');
    duplicates (molecules: the same SMILES as an earlier graph) are kept unless drop_duplicates. The first val_graphs
    selected graphs of the last shard are held out (validation loss).
    """

    def __init__(self, data_dir, invalid='drop', drop_duplicates=False, val_graphs=1000):
        assert invalid in ('keep', 'drop', 'correct'), invalid
        with open(os.path.join(data_dir, 'meta.json')) as f:
            meta = json.load(f)
        self.data_dir, self.settings, self.invalid = data_dir, meta['settings'], invalid
        self.shards = sorted(glob.glob(os.path.join(data_dir, 'shard_*.pt')))
        flags = torch.load(os.path.join(data_dir, 'flags.pt'))
        if len(self.shards) != int(flags['shard'].max()) + 1:
            raise ValueError(f'{data_dir}: {len(self.shards)} shards but flags.pt covers {int(flags["shard"].max()) + 1}'
                             f' (generation not finished? rerun generate_pairs.py)')
        keep = ~flags['nan']
        if invalid == 'drop':
            keep &= flags['valid']
        if drop_duplicates and 'duplicate' in flags:
            keep &= ~flags['duplicate']
        self.selected = [flags['index'][keep & (flags['shard'] == i)].long() for i in range(len(self.shards))]
        last = self.selected[-1]
        self.val_index, self.selected[-1] = last[:val_graphs], last[val_graphs:]
        self.n_train = sum(len(s) for s in self.selected)
        first = torch.load(self.shards[0])
        self.node_classes = first['x_t'].size(-1) if 'x_t' in first else 1     # 1: no node types
        counts = {k: int(v.sum()) for k, v in flags.items() if v.dtype == torch.bool}
        print(f'{data_dir}: {flags["nan"].numel()} graphs {counts}; {self.n_train} training graphs '
              f'(invalid: {invalid}, drop_duplicates: {drop_duplicates}), {len(self.val_index)} validation graphs')
        if self.n_train == 0:
            raise ValueError('No training graph')

    def load(self, i, index):
        """The graphs `index` of shard i, with the target of the selection."""
        shard = torch.load(self.shards[i])
        out = {key: shard[key][index] for key in ('n_nodes', 'x_t', 'a_t', 'x_1', 'a_1') if key in shard}
        if self.invalid == 'correct' and 'a_1_corr' in shard:
            out['a_1'] = shard['a_1_corr'][index]
        out['t'] = shard['t']
        return out

    def validation(self):
        return self.load(len(self.shards) - 1, self.val_index)

    def batches(self, batch_size, generator=None):
        """One epoch: the shards in random order, each one shuffled and cut into batches."""
        for i in torch.randperm(len(self.shards), generator=generator).tolist():
            index = self.selected[i][torch.randperm(len(self.selected[i]), generator=generator)]
            if len(index) == 0:
                continue
            data = self.load(i, index)
            for start in range(0, len(index), batch_size):
                yield {k: (v[start:start + batch_size] if k != 't' else v) for k, v in data.items()}


def dense_batch(batch, max_num_nodes, n_edge_types, device):
    """
    Dense tensors of a batch of pairs: node_mask (bs, n); the stored states x_t (bs, S, n, dx) (None without node
    types) and a_t (bs, S, n, n, de), symmetric with zeros on the diagonal and the padding; the targets x_1 (bs, n),
    a_1 (bs, n, n) (classes); t (S,) the times of the stored states.
    """
    n = max_num_nodes
    n_nodes = batch['n_nodes'].long().to(device)
    bs = n_nodes.size(0)
    node_mask = torch.arange(n, device=device)[None] < n_nodes[:, None]
    triu = torch.triu_indices(n, n, 1, device=device)
    a_up = batch['a_t'].to(device).float()                                  # (bs, S, E, de)
    S = a_up.size(1)
    a_t = a_up.new_zeros(bs, S, n, n, n_edge_types)
    a_t[:, :, triu[0], triu[1]] = a_up
    a_t = symmetrize_upper(a_t.flatten(0, 1)).view(bs, S, n, n, n_edge_types)
    a_1 = torch.zeros(bs, n, n, dtype=torch.long, device=device)
    a_1[:, triu[0], triu[1]] = batch['a_1'].to(device).long()
    a_1 = a_1 + a_1.transpose(1, 2)
    x_t = batch['x_t'].to(device).float() if 'x_t' in batch else None
    x_1 = batch['x_1'].to(device).long() if 'x_1' in batch else None
    return node_mask, x_t, a_t, x_1, a_1, batch['t'].to(device).float()


def synthetic_states(x_0, a_0, x_1, a_1, node_mask, node_table, edge_table, steps):
    """
    The conditional quantile path from the noise towards the generated graph: each element of x_0 / a_0 transported
    to t_s (grid of the tables) by the quantile map of its class in x_1 / a_1, s = steps[g] for the graph g.
    Graphs with the same s are mapped together. x_0 None: no node types.
    """
    adj_mask = (node_mask[:, :, None] & node_mask[:, None, :]).float()
    x_s = x_0.clone() if x_0 is not None else None
    a_s = a_0.clone()
    for s in steps.unique().tolist():
        if s == 0:
            continue
        g = steps == s
        e = torch.nn.functional.one_hot(a_1[g], a_0.size(-1)).to(a_0.dtype)
        a_s[g] = symmetrize_upper(quantile_map(a_0[g], e, edge_table, 0, s)) * adj_mask[g].unsqueeze(-1)
        if x_0 is not None:
            e = torch.nn.functional.one_hot(x_1[g], x_0.size(-1)).to(x_0.dtype)
            x_s[g] = quantile_map(x_0[g], e, node_table, 0, s) * node_mask[g].unsqueeze(-1).float()
    return x_s, a_s
