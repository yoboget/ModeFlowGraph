"""
Distillation data: generates graphs with a deterministic Dirichlet path sampler of a trained teacher (by default
'quantile_map' with the argmax at the last step, so that the initial noise x_0 fixes the graph x_1) and stores, for
each graph, the teacher's states at n_steps times of its trajectory, the final prediction and the generated graph,
with flags (valid, NaN, connected, duplicate) and the valency-corrected graph.

    python generate_pairs.py --dataset qm9 --model_dir ./checkpoints/qm9/<run>/files/ --dirichlet_scale 3 \\
        --nfe 128 --n_graphs 100000 --n_steps 16

The script has its own arguments (it does not use utils/parser.py). The teacher:
    --dataset          default qm9 (config/<dataset>.yaml)
    --model_dir        directory of the teacher's checkpoint (required), best_run_fcd_ema.pt (molecules) or
                       best_run_avg_ema.pt
    --input            state or sufficient. --dirichlet_scale, --schedule, --clock_concentration (Beta clock):
                       default those of the training, read from the
                       checkpoint (they must match it, except the scale and the schedule with input sufficient and no
                       time input). The other settings of the training (time input, number of modes, training method,
                       schedule_c) are always those of the checkpoint
    --nfe              teacher's number of sampling steps T (default 128)
    --eta, --lambd     sampler tuned (default eta 0, lambd -1: the quantile map)
    --temperature      sampling temperature (default 1)
    --vf_precision     sampler vector_field: float32 (default) or float64
    --hyp_selection    multi-mode teacher: sample (default) or average
    --wandb            no (default), on or off
The generation (all optional):
    --n_graphs     number of graphs (default 100000)
    --n_steps      number of stored states per trajectory (default 16): steps k = round(linspace(0, T - 1, n_steps)),
                   i.e. t = k / T, always with k = 0 (the noise x_0) and k = T - 1 (the last state before x_1)
    --shard_size   graphs per file (default 10000)
    --sampler      quantile_map (default), tuned (eta = 0 for a deterministic map) or vector_field
    --sample_last  draw the last step from the prediction instead of its argmax (the pairs are then not
                   deterministic: x_1 is a draw from p(x_1 | G_t))
    --state_dtype  float32 (default), float16 or bfloat16 for the stored states and predictions. With --input
                   sufficient the model takes log(z): float16 sets the coordinates below 6e-8 to 0
    --seed         shard i uses the seed seed + i (default 42)
    --out_dir      default ./distill/<dataset>_<sampler>_<input>_<schedule>_scale<scale>_T<T>

Output, in out_dir:
    shard_<i>.pt   dict of tensors for the graphs of shard i (N graphs, n = max_num_nodes, E = n (n - 1) / 2 edges
                   of the upper triangle, in the order of torch.triu_indices(n, n, 1)):
                     n_nodes (N,)             the nodes of a graph are its first n_nodes nodes
                     k (S,), t (S,)           the stored steps and their times t = k / T
                     x_t (N, S, n, dx)        node states (0 on the padding nodes); absent without node types
                     a_t (N, S, E, de)        edge states
                     p_x1 (N, n, dx), p_a1 (N, E, de)   prediction p(z_1 | G_t) at the last step (k = T - 1)
                     x_1 (N, n), a_1 (N, E)   generated graph: node and edge classes (0 on the padding)
                     a_1_corr (N, E)          molecules: edges of the valency-corrected graph (eval.mol_metrics.
                                              correct_mol, which only lowers bond orders), = a_1 for a valid graph
                     nan (N,)                 the state or the prediction became NaN / infinite (meaningless graph)
                     valid (N,)               molecules: valid without correction (the 'valid' metric); otherwise
                                              not nan
                     connected (N,)           molecules: a single fragment after correction
                     smiles                   molecules: list of the SMILES of the corrected largest fragment (the
                                              molecule the metrics evaluate), '' for a NaN graph
    flags.pt       the flags of every graph, shards concatenated in order: nan, valid, connected, duplicate (the same
                   SMILES as an earlier graph, molecules only), shard and index (position of the graph in its shard)
    meta.json      the settings of the generation and the counts of the flags
Existing shards are skipped (the settings must be the same: checked against meta.json), so rerunning the same command
resumes the generation; flags.pt and meta.json are rewritten at the end.
"""
import argparse
import json
import os
import time

import torch
import wandb
from rdkit import Chem, rdBase

from dataset import get_dataset
from eval.mol_metrics import atomic_numbers, construct_mol, correct_mol, valid_mol_can_with_seg
from trainer import Trainer
from utils.distill import MOLECULES, model_config

SAMPLERS = ('quantile_map', 'tuned', 'vector_field')
DTYPES = {'float32': torch.float32, 'float16': torch.float16, 'bfloat16': torch.bfloat16}


def parse_pair_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # teacher
    parser.add_argument('--dataset', default='qm9')
    parser.add_argument('--model_dir',
                        default= './checkpoints/qm9/dirichlet_sufficient_small-nu0v78a0/files',
                        help="Directory of the teacher's checkpoint")
    parser.add_argument('--input', choices=['state', 'sufficient'], default=None,
                        help='Denoiser input (default: that of the checkpoint)')
    parser.add_argument('--dirichlet_scale', type=float, default=None, help='Default: that of the checkpoint')
    parser.add_argument('--schedule', choices=['cosine', 'linear', 'sparse'], default=None,
                        help='Default: that of the checkpoint')
    parser.add_argument('--clock_concentration', type=float, default=None,
                        help='Beta clock concentration c (1: the Dirichlet path). Default: that of the checkpoint')
    parser.add_argument('--nfe', type=int, default=128, help="Teacher's number of sampling steps T")
    parser.add_argument('--eta', type=float, default=0., help="Sampler 'tuned' (0: deterministic)")
    parser.add_argument('--lambd', type=float, default=-1., help="Sampler 'tuned' (< 0: lambda = infinity)")
    parser.add_argument('--temperature', type=float, default=1.)
    parser.add_argument('--vf_precision', choices=['float32', 'float64'], default='float32')
    parser.add_argument('--hyp_selection', choices=['sample', 'average'], default='sample')
    parser.add_argument('--wandb', choices=['no', 'on', 'off'], default='no')
    # generation
    parser.add_argument('--n_graphs', type=int, default=100000)
    parser.add_argument('--n_steps', type=int, default=16, help='Stored states per trajectory')
    parser.add_argument('--shard_size', type=int, default=10000, help='Graphs per file')
    parser.add_argument('--sampler', choices=SAMPLERS, default='quantile_map')
    parser.add_argument('--sample_last', action='store_true',
                        help='Draw the last step from the prediction instead of its argmax')
    parser.add_argument('--state_dtype', choices=list(DTYPES), default='float32')
    parser.add_argument('--seed', type=int, default=42, help='Shard i uses seed + i')
    parser.add_argument('--out_dir', default=None)
    return parser.parse_args()


def stored_steps(T, n_steps):
    """n_steps steps k evenly spaced in [0, T - 1] (fewer if T < n_steps)."""
    return sorted({round(i * (T - 1) / max(n_steps - 1, 1)) for i in range(n_steps)})


class Recorder:
    """Sampler.record_hook: keeps the states of the current batch at the stored steps and the last prediction."""

    def __init__(self, steps, T, triu, dtype):
        self.steps, self.T, self.triu, self.dtype = set(steps), T, triu, dtype
        self.batches = []
        self.x_t, self.a_t = [], []

    def upper(self, a):
        return a[:, self.triu[0], self.triu[1]]

    def __call__(self, k, x_t, a_t, p_x1, p_a1, node_mask):
        if k == 0:
            self.x_t, self.a_t = [], []
        if k in self.steps:
            self.x_t.append(x_t.to(self.dtype).cpu())
            self.a_t.append(self.upper(a_t).to(self.dtype).cpu())
        if k == self.T - 1:
            self.batches.append({'x_t': torch.stack(self.x_t, 1), 'a_t': torch.stack(self.a_t, 1),
                                 'p_x1': p_x1.to(self.dtype).cpu(), 'p_a1': self.upper(p_a1).to(self.dtype).cpu()})

    def collect(self):
        out = {key: torch.cat([b[key] for b in self.batches]) for key in self.batches[0]}
        self.batches = []
        return out


def molecule_flags(x, a, n_nodes, nan, dataset, triu):
    """valid (no correction needed), connected, SMILES of the corrected largest fragment and the corrected edges of
    each graph (CPU tensors x (N, n), a (N, n, n), n_nodes (N,), nan (N,))."""
    rdBase.DisableLog('rdApp.*')
    atomic = atomic_numbers(dataset)
    a_corr = a.clone()
    valid, connected, smiles = [], [], []
    for i in range(x.size(0)):
        if nan[i]:
            valid.append(False), connected.append(False), smiles.append('')
            continue
        n = int(n_nodes[i])
        mol = construct_mol(x[i, :n].numpy(), a[i, :n, :n].numpy(), atomic)
        cmol, no_correct = correct_mol(mol)
        valid.append(bool(no_correct))
        # correct_mol only lowers or removes bonds, the atoms keep their indices
        corr = torch.zeros(n, n, dtype=a.dtype)
        for b in cmol.GetBonds():
            u, v, order = b.GetBeginAtomIdx(), b.GetEndAtomIdx(), int(b.GetBondType())
            corr[u, v] = corr[v, u] = order
        a_corr[i, :n, :n] = corr
        sm = Chem.MolToSmiles(cmol, isomericSmiles=True)
        connected.append('.' not in sm)
        vcmol = valid_mol_can_with_seg(cmol)
        smiles.append(Chem.MolToSmiles(vcmol) if vcmol is not None else '')
    return (torch.tensor(valid), torch.tensor(connected), smiles, a_corr[:, triu[0], triu[1]])


def write_flags(out_dir, n_shards, molecules):
    """flags.pt: the flags of every shard concatenated, with duplicate (molecules: SMILES of an earlier graph)."""
    flags = {key: [] for key in ('nan', 'valid', 'connected', 'shard', 'index')}
    all_smiles = []
    for i in range(n_shards):
        shard = torch.load(os.path.join(out_dir, f'shard_{i:04d}.pt'))
        n = shard['nan'].size(0)
        for key in ('nan', 'valid', 'connected'):
            if key in shard:
                flags[key].append(shard[key])
        flags['shard'].append(torch.full((n,), i, dtype=torch.int32))
        flags['index'].append(torch.arange(n, dtype=torch.int32))
        all_smiles += shard.get('smiles', [])
    flags = {k: torch.cat(v) for k, v in flags.items() if v}
    if molecules:
        seen, duplicate = set(), []
        for s in all_smiles:
            duplicate.append(bool(s) and s in seen)
            seen.add(s)
        flags['duplicate'] = torch.tensor(duplicate)
    torch.save(flags, os.path.join(out_dir, 'flags.pt'))
    counts = {k: int(v.sum()) for k, v in flags.items() if v.dtype == torch.bool}
    counts['graphs'] = int(flags['nan'].numel())
    return counts


def main():
    pair = parse_pair_args()
    config = model_config(pair.dataset, pair.model_dir, pair.input, pair.dirichlet_scale, pair.schedule, pair.nfe,
                          pair.sampler, not pair.sample_last, pair.hyp_selection, pair.temperature, pair.lambd,
                          pair.eta, pair.vf_precision, pair.clock_concentration)
    if config.model.prior != 'dirichlet':
        raise ValueError(f"The pairs need a Dirichlet path sampler, i.e. the 'dirichlet' prior: the config of "
                         f"{pair.dataset} has '{config.model.prior}'")
    schedule = config.model.schedule
    if pair.sampler == 'vector_field' and schedule == 'sparse':
        raise ValueError("'vector_field' does not support the 'sparse' schedule: pass --schedule cosine or linear")
    if pair.sampler == 'tuned' and config.sampling.eta != 0:
        print(f'WARNING: tuned with eta = {config.sampling.eta:g}: the trajectories are stochastic, x_0 does not fix '
              f'the graph (eta = 0 for a deterministic map)')
    T = config.model.T
    steps = stored_steps(T, pair.n_steps)
    molecules = pair.dataset in MOLECULES

    clock = f'_clock{config.model.clock_concentration:g}' if config.model.clock_concentration != 1 else ''
    out_dir = pair.out_dir or os.path.join(
        'distill', f'{pair.dataset}_{pair.sampler}_{config.model.input}_{schedule}_'
                   f'scale{config.model.dirichlet_scale:g}{clock}_T{T}')
    os.makedirs(out_dir, exist_ok=True)
    settings = {'dataset': pair.dataset, 'model_dir': pair.model_dir, 'sampler': pair.sampler, 'T': T,
                'steps': steps, 'input': config.model.input, 'time_input': bool(config.model.time_input),
                'schedule': schedule, 'dirichlet_scale': config.model.dirichlet_scale,
                'greedy_last_step': not pair.sample_last, 'eta': config.sampling.eta, 'lambd': config.sampling.lambd,
                'temperature': config.sampling.temperature, 'state_dtype': pair.state_dtype,
                'shard_size': pair.shard_size, 'seed': pair.seed}
    if config.model.clock_concentration != 1:     # only then: settings of earlier pairs stay comparable
        settings['clock_concentration'] = config.model.clock_concentration
    meta_path = os.path.join(out_dir, 'meta.json')
    if os.path.isfile(meta_path):
        with open(meta_path) as f:
            old = json.load(f)['settings']
        diff = {k: (old.get(k), v) for k, v in settings.items() if old.get(k) != v}
        if diff:
            raise ValueError(f'{out_dir} holds pairs generated with other settings (old, new): {diff}. '
                             f'Pass another --out_dir')
    with open(meta_path, 'w') as f:
        json.dump({'settings': settings}, f, indent=1)

    wandb.init(project=f'ModeFlowGraph_{pair.dataset}_sample', config=config, mode={'no': 'disabled', 'on': 'online', 'off': 'offline'}[pair.wandb],
               name=f'pairs_{os.path.basename(os.path.normpath(out_dir))}')
    dataloader = get_dataset(config)
    trainer = Trainer(dataloader, config)
    sampler = trainer.sampler
    n = sampler.max_num_nodes
    triu = torch.triu_indices(n, n, 1)
    recorder = Recorder(steps, T, triu.to(sampler.device), DTYPES[pair.state_dtype])
    sampler.record_hook = recorder

    n_shards = -(-pair.n_graphs // pair.shard_size)
    for i in range(n_shards):
        path = os.path.join(out_dir, f'shard_{i:04d}.pt')
        if os.path.isfile(path):
            print(f'=== shard {i + 1}/{n_shards}: already in {path}')
            continue
        size = min(pair.shard_size, pair.n_graphs - i * pair.shard_size)
        print(f'=== shard {i + 1}/{n_shards}: {size} graphs', flush=True)
        torch.manual_seed(pair.seed + i)
        start = time.time()
        with torch.no_grad():
            x, a, node_mask, _ = sampler(size, trainer.denoiser, method=pair.sampler)
        states = recorder.collect()
        x, a, n_nodes, nan = x.cpu(), a.cpu(), node_mask.sum(-1).cpu(), sampler.nan_graphs
        shard = {'n_nodes': n_nodes.to(torch.int16), 'k': torch.tensor(steps), 't': torch.tensor(steps) / T,
                 'a_t': states['a_t'], 'p_a1': states['p_a1'], 'a_1': a[:, triu[0], triu[1]].to(torch.uint8),
                 'nan': nan}
        if sampler.has_node_types:
            shard.update(x_t=states['x_t'], p_x1=states['p_x1'], x_1=x.to(torch.uint8))
        if molecules:
            valid, connected, smiles, a_corr = molecule_flags(x, a, n_nodes, nan, pair.dataset, triu)
            shard.update(valid=valid, connected=connected, smiles=smiles, a_1_corr=a_corr.to(torch.uint8))
        else:
            shard['valid'] = ~nan
        tmp = f'{path}.{os.getpid()}.tmp'
        torch.save(shard, tmp)
        os.replace(tmp, path)
        print(f'shard {i + 1}/{n_shards}: {time.time() - start:.1f} s, {int(nan.sum())} NaN, '
              f'{int(shard["valid"].sum())}/{size} valid -> {path}', flush=True)

    counts = write_flags(out_dir, n_shards, molecules)
    with open(meta_path, 'w') as f:
        json.dump({'settings': settings, 'counts': counts}, f, indent=1)
    print(f'{out_dir}: {counts}')
    wandb.finish()


if __name__ == '__main__':
    main()
