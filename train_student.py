"""
Trains a student denoiser on the pairs of a teacher (generate_pairs.py), for sampling with few quantile map steps
(see utils/distill.py).

    python train_student.py --data_dir ./distill/qm9_quantile_map_sufficient_cosine_scale3_T128

Training: each graph of a batch gets a state G_t of its trajectory and its time t, either one of the teacher's stored
states (probability 1 - synthetic) or a synthetic state, the conditional quantile path from x_0 towards x_1 at
t = s / synthetic_T (s uniform in 0, ..., synthetic_T - 1). The loss is the cross-entropy of the teacher's graph x_1
given G_t, averaged over the nodes and the edges (upper triangle). With data_weight > 0, the denoising loss on the
training set (as main.py's training) is added with this weight. The student has the architecture, the input and the
noising (scale, schedule) of the teacher, the input 'state' by default (--student_input), and starts from its weights
(--init teacher) or from scratch.

Evaluation, every eval_every epochs and before training: sampling with eval_sampler and each number of steps of
eval_nfe, n_eval_samples graphs against the validation set (as during main.py's training: no NSPDK), logged as
sampling_ema_nfe<K>/. eval_sampler (one per run, the checkpoints are selected with it):
    quantile_map  the deterministic transport (argmax at the last step): with an exact student, every K gives the
                  teacher's graph of x_0;
    sid           multistep consistency sampling: predict x_1 (a draw from the prediction, the argmax at the last step)
                  and noise it again with fresh noise to the next time. The fresh state is on another graph's path, but
                  it is a sample of the path's marginal p_t, on which the student is trained, so each step gives a
                  sample; the last prediction, from close to the data, is the most accurate.
And on the held-out pairs (val_graphs, EMA model): the losses on the
teacher's states and on synthetic states, and the fraction of graphs whose prediction (argmax) is exactly x_1, from x_0
(t = 0, i.e. the one-step map) and over the stored states.

Checkpoints (EMA model, in the wandb run directory or ./checkpoints/<date> without wandb): best_run_<metric>_nfe<K>
_ema.pt for every K of eval_nfe (metric fcd for molecules, avg otherwise), best_run_<metric>_ema.pt for K = select_nfe
(the file main.py --work_type sample --denoiser_dir <dir> loads, with --nfe K and sampling.id = eval_sampler), and
last.pt. They carry the
teacher's training metadata, so they load like the teacher's checkpoints.

Arguments (all optional except --data_dir):
    --data_dir         generate_pairs.py output directory
    --model_dir        teacher checkpoint directory (default: the one of the pairs)
    --init             teacher (default) or scratch
    --student_input    state (default) or sufficient. The sufficient statistic softmax(alpha(t) log z) is uniform at
                       t = 0 (alpha(0) = 0) and nearly so for small t: a 'sufficient' model does not see the noise x_0,
                       so it cannot learn the map x_0 -> x_1 (the first step of every few-step sampler is blind). With
                       an input other than the teacher's, --init teacher copies the weights of the same shape (all but
                       the input layers) and the student is sampled with that input (main.py --input state)
    --epochs 50, --batch_size 256, --lr 1e-4, --ema_decay 0.999, --seed 0
    --synthetic        fraction of synthetic states (default 0.5)
    --synthetic_T      time grid of the synthetic states (default: the teacher's T)
    --synthetic_groups distinct synthetic times per batch (default 16): the graphs of a time are mapped together
    --invalid          drop (default), keep or correct (target: the valency-corrected graph) the invalid graphs
    --drop_duplicates  leave out the graphs with the SMILES of an earlier graph
    --val_graphs       held-out pairs (default 1000, from the last shard)
    --data_weight      weight of the denoising loss on the training set (default 0)
    --eval_sampler     quantile_map (default) or sid
    --eval_nfe         numbers of sampling steps of the evaluation (default 1 2 4 8)
    --select_nfe       the number of steps of best_run_<metric>_ema.pt (default 4)
    --eval_every       epochs between evaluations (default 1)
    --n_eval_samples   default log.n_val_samples of the config
    --baseline_only    only the teacher baseline: n_eval_samples generated graphs x_1 of the last shard, evaluated
                       like the samples (sampling_ema_teacher/), then stop (it is also computed before training)
    --wandb            on (default), off or no
"""
import argparse
import copy
import os
import time

import torch
import torch.nn.functional as F
import wandb

from dataset import get_dataset
from logger import get_save_dir, save_model
from trainer import Trainer, update_ema
from utils.distill import MOLECULES, PairData, checkpoint_file, dense_batch, model_config, synthetic_states
from utils.func import batch_to_dense, get_edge_mask
from utils.modes import to_class_logits
from utils.noising import BetaQuantileTable, NoiserDirichlet


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data_dir', default='./distill/qm9_quantile_map_sufficient_cosine_scale3_T128/', help='generate_pairs.py output directory')
    p.add_argument('--model_dir', default='./checkpoints/qm9/dirichlet_state_small/files',
                   help='Teacher checkpoint directory (default: that of the pairs)')
    p.add_argument('--init', choices=['teacher', 'scratch'], default='teacher')
    p.add_argument('--student_input', choices=['state', 'sufficient'], default='state',
                   help="Input of the student (default state: with 'sufficient' the model does not see x_0)")
    p.add_argument('--epochs', type=int, default=500)
    p.add_argument('--batch_size', type=int, default=256)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--ema_decay', type=float, default=0.999)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--synthetic', type=float, default=0.5, help='Fraction of synthetic states')
    p.add_argument('--synthetic_T', type=int, default=None, help="Time grid of the synthetic states (default: the "
                                                                  "teacher's T)")
    p.add_argument('--synthetic_groups', type=int, default=16, help='Distinct synthetic times per batch')
    p.add_argument('--invalid', choices=['drop', 'keep', 'correct'], default='drop')
    p.add_argument('--drop_duplicates', action='store_true')
    p.add_argument('--val_graphs', type=int, default=1000)
    p.add_argument('--data_weight', type=float, default=0., help='Weight of the denoising loss on the training set')
    p.add_argument('--eval_sampler', choices=['quantile_map', 'sid'], default='quantile_map',
                   help='Sampler of the evaluation (and of the checkpoint selection)')
    p.add_argument('--eval_nfe', type=int, nargs='+', default=[1, 2, 4, 8])
    p.add_argument('--select_nfe', type=int, default=4)
    p.add_argument('--eval_every', type=int, default=1)
    p.add_argument('--n_eval_samples', type=int, default=None)
    p.add_argument('--baseline_only', action='store_true',
                   help='only evaluate the teacher graphs (sampling_ema_teacher/) and stop')
    p.add_argument('--log_every', type=int, default=200, help='Steps between the logs of the training loss')
    p.add_argument('--wandb', choices=['no', 'on', 'off'], default='no')
    a = p.parse_args()
    assert 0. <= a.synthetic <= 1., a.synthetic
    if a.select_nfe not in a.eval_nfe:
        a.eval_nfe = sorted(set(a.eval_nfe) | {a.select_nfe})
    return a


def partial_init(model, path, k):
    """
    The teacher's weights where the student has a parameter of the same name and shape. The node input layer of a
    'state' student takes [x_t (k), t, 1 - t, extra features] and that of a 'sufficient' teacher [phi (k), extra
    features] (utils/model_input.py): a weight with 2 more input columns gets the teacher's columns of phi on x_t,
    zeros on (t, 1 - t) and the teacher's columns of the extra features (and conversely for a 'sufficient' student).
    The student starts by reading x_t as phi, exact at low noise where both are close to the vertex.
    """
    teacher = torch.load(path, map_location='cpu', weights_only=False)['denoiser']
    own = model.state_dict()
    loaded, mapped = {}, []
    for name, v in teacher.items():
        if name not in own:
            continue
        w = own[name]
        if w.shape == v.shape:
            loaded[name] = v
        elif w.dim() == 2 and w.size(0) == v.size(0) and w.size(1) == v.size(1) + 2:     # teacher sufficient
            loaded[name] = torch.cat((v[:, :k], torch.zeros_like(v[:, :2]), v[:, k:]), 1)
            mapped.append(name)
        elif w.dim() == 2 and w.size(0) == v.size(0) and w.size(1) == v.size(1) - 2:     # teacher state
            loaded[name] = torch.cat((v[:, :k], v[:, k + 2:]), 1)
            mapped.append(name)
    model.load_state_dict(loaded, strict=False)
    random = sorted(set(own) - set(loaded))
    print(f'Student initialized from {path}: {len(loaded)}/{len(own)} tensors, input columns mapped: {mapped}, '
          f'random: {random}')


class Student:
    def __init__(self, args):
        self.args = args
        self.data = PairData(args.data_dir, args.invalid, args.drop_duplicates, args.val_graphs)
        st = self.data.settings
        if st['sampler'] not in ('quantile_map', 'tuned', 'vector_field'):
            raise ValueError(f"Pairs of the sampler {st['sampler']}")
        if not st['greedy_last_step']:
            print('WARNING: pairs generated with a drawn last step: x_1 is not a function of x_0')
        self.dataset = st['dataset']
        model_dir = args.model_dir or st.get('model_dir') or st.get('denoiser_dir')
        student_input = args.student_input or st['input']
        self.config = model_config(self.dataset, model_dir, student_input, st['dirichlet_scale'], st['schedule'],
                                   T=st['T'], sampler=args.eval_sampler, greedy_last_step=True,
                                   clock_concentration=st.get('clock_concentration', 1.))
        self.config.sampling.fast_eval = True               # evaluation as during training (validation set)
        if student_input != st['input']:
            self.config.model.time_input = False
        # the Trainer loads the teacher's checkpoint only if the student has its input (otherwise: partial_init)
        same_model = student_input == st['input']
        if args.init == 'scratch' or not same_model:
            self.config.work_type = 'train'
        if self.config.model.num_modes > 1:
            raise NotImplementedError('Distillation of a multi-mode teacher')
        self.loaders = get_dataset(self.config)
        self.trainer = Trainer(self.loaders, self.config)
        tr = self.trainer
        if args.init == 'teacher' and not same_model:
            partial_init(tr.denoiser, os.path.join(model_dir, checkpoint_file(self.dataset)),
                         self.data.node_classes)
            tr.denoiser_ema = copy.deepcopy(tr.denoiser).eval()
        self.device = tr.device
        self.model, self.ema = tr.denoiser, tr.denoiser_ema
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=args.lr, amsgrad=True, weight_decay=1e-11)
        self.n = tr.max_num_nodes
        self.scale, self.schedule = self.config.model.dirichlet_scale, self.config.model.schedule
        self.clock = self.config.model.clock_concentration

        # quantile tables of the synthetic states (time grid synthetic_T)
        self.synthetic_T = args.synthetic_T or st['T']
        noiser = NoiserDirichlet(self.synthetic_T, scale=self.scale, schedule=self.schedule,
                                 clock_concentration=self.clock)
        first = torch.load(self.data.shards[0])
        self.has_node_types = 'x_t' in first
        self.n_edge_types = first['a_t'].size(-1)
        if float(first['t'][0]) != 0.:
            raise ValueError('The first stored state must be the noise x_0 (t = 0)')
        self.edge_table = BetaQuantileTable(noiser, self.n_edge_types, device=self.device)
        self.node_table = (BetaQuantileTable(noiser, first['x_t'].size(-1), device=self.device)
                           if self.has_node_types else None)
        del first
        self.n_eval = args.n_eval_samples or self.config.log.n_val_samples
        self.metric = 'fcd' if self.dataset in MOLECULES else 'avg'
        self.best_run = {}
        self.step = 0

    # ------------------------------------------------------------------------------------------------ losses

    def loss(self, model, x_t, a_t, node_mask, t, x_1, a_1):
        """Cross-entropy of (x_1, a_1) given G_t = (x_t, a_t) at the times t (bs,), averaged over the nodes and the
        edges (upper triangle). Returns the loss and the graphs whose argmax prediction is exactly the target."""
        tr = self.trainer
        if x_t is None:
            x_t = node_mask.unsqueeze(-1).float()
        x_in, a_in = tr.model_input(x_t, a_t, node_mask, t)
        x_logits, a_logits = tr.to_denoiser(model(x_in, a_in, node_mask), x_t, a_t, t)
        a_logits = to_class_logits(a_logits)
        edges = get_edge_mask(node_mask).bool().triu(1)
        ce_a = F.cross_entropy(a_logits[edges], a_1[edges], reduction='sum')
        wrong = ((a_logits.argmax(-1) != a_1) & edges).flatten(1).any(1)
        n_el = edges.sum()
        ce_x = torch.zeros((), device=self.device)
        if x_1 is not None and x_t.size(-1) > 1:
            ce_x = F.cross_entropy(x_logits[node_mask], x_1[node_mask], reduction='sum')
            wrong |= ((x_logits.argmax(-1) != x_1) & node_mask).any(1)
            n_el = n_el + node_mask.sum()
        return (ce_x + ce_a) / n_el.clamp_min(1), ~wrong

    def states(self, x_all, a_all, x_1, a_1, node_mask, t_stored, generator=None):
        """A state per graph: a stored one or (probability synthetic) a synthetic one. Returns x_t, a_t, t (bs,)."""
        bs, S = a_all.shape[:2]
        dev = self.device
        j = torch.randint(S, (bs,), device=dev, generator=generator)
        b = torch.arange(bs, device=dev)
        x_t = x_all[b, j] if x_all is not None else None
        a_t, t = a_all[b, j], t_stored[j]
        syn = torch.rand(bs, device=dev, generator=generator) < self.args.synthetic
        if syn.any():
            times = torch.randint(self.synthetic_T, (self.args.synthetic_groups,), device=dev, generator=generator)
            steps = times[torch.randint(len(times), (int(syn.sum()),), device=dev, generator=generator)]
            x_0 = x_all[syn, 0] if x_all is not None else None
            x_s, a_s = synthetic_states(x_0, a_all[syn, 0], x_1[syn] if x_1 is not None else None, a_1[syn],
                                        node_mask[syn], self.node_table, self.edge_table, steps)
            a_t = a_t.clone()
            a_t[syn] = a_s
            if x_t is not None:
                x_t = x_t.clone()
                x_t[syn] = x_s
            t = t.clone()
            t[syn] = steps.float() / self.synthetic_T
        return x_t, a_t, t

    def data_loss(self, batch):
        """Denoising loss on a training batch (the training of main.py)."""
        tr = self.trainer
        X, A, mask = batch_to_dense(batch.to(self.device), max_num_nodes=self.n)
        t = torch.rand(X.size(0), device=self.device)
        x_t, a_t, _ = tr.noiser(X, A, mask, t)
        x_1 = X.argmax(-1) if X.size(-1) > 1 else None
        return self.loss(self.model, x_t if X.size(-1) > 1 else None, a_t, mask, t, x_1, A.argmax(-1))[0]

    # ---------------------------------------------------------------------------------------------- training

    def train(self):
        a = self.args
        start = time.time()
        data_iter = None
        self.teacher_baseline()
        if a.baseline_only:
            return
        self.evaluate(epoch=0)
        for epoch in range(1, a.epochs + 1):
            running, n_batches = {'loss': 0., 'distill': 0., 'data': 0.}, 0
            for batch in self.data.batches(a.batch_size):
                self.model.train()
                node_mask, x_all, a_all, x_1, a_1, t_stored = dense_batch(batch, self.n, self.n_edge_types,
                                                                          self.device)
                x_t, a_t, t = self.states(x_all, a_all, x_1, a_1, node_mask, t_stored)
                distill, _ = self.loss(self.model, x_t, a_t, node_mask, t, x_1, a_1)
                loss = distill
                if a.data_weight > 0:
                    try:
                        data_batch = next(data_iter)
                    except (StopIteration, TypeError):
                        data_iter = iter(self.loaders['train'])
                        data_batch = next(data_iter)
                    data = self.data_loss(data_batch)
                    loss = loss + a.data_weight * data
                    running['data'] += data.item()
                self.opt.zero_grad()
                loss.backward()
                self.opt.step()
                update_ema(self.model, self.ema, a.ema_decay)
                self.step += 1
                n_batches += 1
                running['loss'] += loss.item()
                running['distill'] += distill.item()
                if self.step % a.log_every == 0:
                    logs = {k: v / n_batches for k, v in running.items()}
                    wandb.log({'train/': logs, 'train/epoch': epoch}, step=self.step)
                    print(f'epoch {epoch}, step {self.step}: {logs} ({time.time() - start:.0f} s)', flush=True)
            print(f'=== epoch {epoch} done: {n_batches} batches, {time.time() - start:.0f} s', flush=True)
            if epoch % a.eval_every == 0 or epoch == a.epochs:
                self.evaluate(epoch)
            self.save_last(epoch)

    # -------------------------------------------------------------------------------------------- evaluation

    @torch.no_grad()
    def evaluate(self, epoch):
        self.ema.eval()
        devices = [self.device] if self.device.type == 'cuda' else []
        with torch.random.fork_rng(devices=devices):        # the training randomness is left as it was
            torch.manual_seed(self.args.seed)
            val = self.validation()
            print(f'epoch {epoch}, validation pairs: {val}', flush=True)
            wandb.log({'val/': val, 'val/epoch': epoch}, step=self.step)
            for K in self.args.eval_nfe:
                metrics = self.sample(K)
                key = f'{self.metric}_nfe{K}_ema'
                if self.metric in metrics:
                    self.best_run = save_model(metrics[self.metric], self.best_run, (self.ema, self.opt), self.step,
                                               key, meta=self.trainer.meta)
                    if K == self.args.select_nfe:
                        self.best_run = save_model(metrics[self.metric], self.best_run, (self.ema, self.opt),
                                                   self.step, f'{self.metric}_ema', meta=self.trainer.meta)

    def validation(self):
        """Losses and exact-match fractions of the EMA model on the held-out pairs."""
        data = self.data.validation()
        if len(data['n_nodes']) == 0:
            return {}
        sums = {'loss_teacher': 0., 'loss_synthetic': 0., 'exact_x0': 0., 'exact_teacher': 0.,
                'exact_synthetic': 0.}
        n = 0
        bs = self.args.batch_size
        for start in range(0, len(data['n_nodes']), bs):
            batch = {k: (v[start:start + bs] if k != 't' else v) for k, v in data.items()}
            node_mask, x_all, a_all, x_1, a_1, t_stored = dense_batch(batch, self.n, self.n_edge_types, self.device)
            m, S = node_mask.size(0), a_all.size(1)
            for j in range(S):           # every stored state
                loss, exact = self.loss(self.ema, x_all[:, j] if x_all is not None else None, a_all[:, j],
                                        node_mask, t_stored[j].expand(m), x_1, a_1)
                sums['loss_teacher'] += loss.item() * m / S
                sums['exact_teacher'] += exact.float().sum().item() / S
                if j == 0:
                    sums['exact_x0'] += exact.float().sum().item()
            steps = torch.randint(self.synthetic_T, (m,), device=self.device)
            x_s, a_s = synthetic_states(x_all[:, 0] if x_all is not None else None, a_all[:, 0], x_1, a_1,
                                        node_mask, self.node_table, self.edge_table, steps)
            loss, exact = self.loss(self.ema, x_s, a_s, node_mask, steps.float() / self.synthetic_T, x_1, a_1)
            sums['loss_synthetic'] += loss.item() * m
            sums['exact_synthetic'] += exact.float().sum().item()
            n += m
        return {k: v / n for k, v in sums.items()}

    def sample(self, K):
        """n_eval graphs with K steps of eval_sampler (EMA model), evaluated against the validation set."""
        sampler = self.trainer.sampler
        sampler.noiser = NoiserDirichlet(K, scale=self.scale, schedule=self.schedule, clock_concentration=self.clock)
        sampler.T = K
        sampler.node_table = sampler.edge_table = None       # rebuilt for this grid
        X, A, mask, mask_adj = sampler(self.n_eval, self.ema, method=self.args.eval_sampler)
        metrics = self.trainer.eval_samples(X, A, mask, mask_adj, step=self.step, ema=True,
                                            invalid=sampler.nan_graphs, log_suffix=f'_nfe{K}')
        print(f'student, {self.args.eval_sampler}, {K} steps: {metrics}', flush=True)
        return metrics

    @torch.no_grad()
    def teacher_baseline(self):
        """
        The teacher's own graphs, evaluated like the student's samples (n_eval graphs against the validation set),
        logged as sampling_ema_teacher/: the first n_eval graphs of the last shard as generated (without the
        selection of --invalid / --drop_duplicates nor the correction; NaN graphs count as invalid). The reference
        of the student: with exact distillation it reaches these metrics.
        """
        i = len(self.data.shards) - 1
        shard = torch.load(self.data.shards[i])
        index = torch.arange(min(self.n_eval, len(shard['n_nodes'])))
        batch = {k: shard[k][index] for k in ('n_nodes', 'x_1', 'a_1', 'nan') if k in shard}
        del shard
        node_mask = torch.arange(self.n)[None] < batch['n_nodes'].long()[:, None]
        triu = torch.triu_indices(self.n, self.n, 1)
        A = torch.zeros(len(index), self.n, self.n, dtype=torch.long)
        A[:, triu[0], triu[1]] = batch['a_1'].long()
        A = A + A.transpose(1, 2)
        X = batch['x_1'].long() if 'x_1' in batch else node_mask.long()
        mask_adj = node_mask[:, :, None] & node_mask[:, None, :]
        X, A, node_mask, mask_adj = (v.to(self.device) for v in (X * node_mask, A * mask_adj, node_mask, mask_adj))
        invalid = batch['nan'].bool() if 'nan' in batch else None
        metrics = self.trainer.eval_samples(X, A, node_mask, mask_adj, step=self.step, ema=True, invalid=invalid,
                                            log_suffix='_teacher')
        print(f'teacher baseline ({len(index)} generated graphs of {self.data.shards[i]}): {metrics}', flush=True)
        return metrics

    def save_last(self, epoch):
        torch.save({'epoch': epoch, 'iteration': self.step, 'denoiser': self.ema.state_dict(),
                    'model': self.model.state_dict(), 'optimizer': self.opt.state_dict(), 'meta': self.trainer.meta,
                    'args': vars(self.args)}, os.path.join(get_save_dir(), 'last.pt'))


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    name = f'student_{os.path.basename(os.path.normpath(args.data_dir))}_{args.init}_{args.eval_sampler}'
    wandb.init(project='ModeFlowGraph_distill', config=vars(args), name=name,
               mode={'no': 'disabled', 'on': 'online', 'off': 'offline'}[args.wandb])
    student = Student(args)
    wandb.config.update({'teacher': copy.deepcopy(dict(student.config)), 'pairs': student.data.settings},
                        allow_val_change=True)
    student.train()
    wandb.finish()


if __name__ == '__main__':
    main()
