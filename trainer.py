import time
import copy
import torch
import torch.nn.functional as F

from torch_geometric.data import Batch

from utils.extra_feat import ExtraFeatures
from utils.noising import NoiserDense, NoiserDirichlet, get_distribution
from utils.star import NoiserStar
from utils.func import batch_to_dense, get_edge_mask
from utils.model_input import ModelInput
from utils.modes import mode_loss, to_class_logits
from utils.node_distribution import get_num_nodes_distribution
from eval.metrics import SamplingMetrics
from models.loaders import load_denoiser, checkpoint_meta
from logger import RunningMetric, save_model
from sample import Sampler


class Trainer:
    def __init__(self, loaders, config):
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(f'Run on {self.device}')

        self.sampling = config.work_type == 'sample'
        if not self.sampling:
            config.denoiser_dir = None

        self.loaders = loaders
        self.extra_features = ExtraFeatures(config)
        self.prior = config.model.prior
        self.num_modes = config.model.get('num_modes', 1)
        self.hyp_loss = config.model.get('hyp_loss', 'wta')
        self.hyp_temperature = config.model.get('hyp_temperature', 1.)
        # What the denoiser outputs, 'denoiser' p(z_1 | G_t) or 'cavity' p(z_1 | G_t without z_t) (see
        # NoiserDense.convert_parametrization). Both are trained with the cross-entropy of G_1: a cavity output is
        # first converted to the denoiser, so it is the cavity at the optimum.
        self.training_method = config.model.get('training_method', 'denoiser')

        ### LOAD MODELS ###
        self.denoiser, self.opt = load_denoiser(config, loaders, self.extra_features, self.device,
                                                prior=config.model.prior, denoiser_dir=config.denoiser_dir)
        # The EMA model is only used for validation and sampling, never trained directly
        self.denoiser_ema = copy.deepcopy(self.denoiser).eval()

        # Extract configuration variables
        self.epochs = config.training.epochs
        self.max_num_nodes = config.data.max_num_nodes
        # Training / validation batches are padded to their largest graph, unless the model depends on the padding
        # (statistics over all node slots: batch_norm, graph_norm, DiGress's global features), which then needs the
        # same padding as the sampler, max_num_nodes.
        padding_invariant = (config.model.architecture != 'digress'
                             and config.model.normalization not in ('batch_norm', 'graph_norm'))
        self.pad_to = None if padding_invariant else self.max_num_nodes

        # Define Logger
        # num_modes > 1 (0 otherwise): 'mode': commitment loss (wta) or responsibility entropy (mixture)
        self.metric_names = ['loss', 'node', 'edge', 'mode']
        self.metrics = RunningMetric(self.metric_names)

        self.n_logging_steps = config.log.n_loggin_steps
        self.n_logging_epochs = config.log.n_loggin_epochs
        self.best_run = {}

        ### NOISING AND SAMPLING ###
        node_marginals, edge_marginals = get_distribution(self.loaders['train'], config.dataset)
        if self.prior == 'dirichlet':
            self.noiser = NoiserDirichlet(config.model.T, scale=config.model.get('dirichlet_scale', 3.),
                                           schedule=config.model.get('schedule', 'cosine'),
                                           clock_concentration=config.model.get('clock_concentration', 1.))
        elif self.prior == 'star':
            # dirichlet_scale is the scale of mu(t) (see utils/star.py)
            self.noiser = NoiserStar(config.model.T, scale=config.model.get('dirichlet_scale', 1.),
                                     schedule=config.model.get('schedule', 'cosine'))
        else:
            self.noiser = NoiserDense(config.model.T, self.prior, node_marginals, edge_marginals,
                                      schedule_c=config.model.get('schedule_c', 2.),
                                      schedule=config.model.get('schedule', 'cosine'))

        # Denoiser input: the noisy state, or the sufficient statistics phi (see utils/model_input.py)
        self.model_input = ModelInput(self.noiser, self.extra_features, config.model.get('input', 'state'),
                                      time_input=config.model.get('time_input', False),
                                      node_marginals=node_marginals, edge_marginals=edge_marginals)
        # Saved with each checkpoint, checked when it is loaded (models/loaders.py)
        self.meta = checkpoint_meta(config)

        self.sampling_method = config.sampling.id
        num_nodes_distribution = get_num_nodes_distribution(self.loaders, self.max_num_nodes, config.dataset)
        self.sampler = Sampler(self.noiser, self.model_input, num_nodes_distribution, self.max_num_nodes,
                               n_node_types=len(node_marginals), batch_size=config.log.sampling_batch_size,
                               device=self.device, hyp_selection=config.sampling.get('hyp_selection', 'sample'),
                               training_method=self.training_method,
                               sampling_method=config.sampling.get('sampling_method', 'denoiser'),
                               greedy_last_step=config.sampling.get('greedy_last_step', False),
                               temperature=config.sampling.get('temperature', 1.),
                               lambd=config.sampling.get('lambd', -1.), eta=config.sampling.get('eta', 1.),
                               vf_precision=config.sampling.get('vf_precision', 'float32'),
                               n_edge_types=len(edge_marginals))

        # NSPDK and PGD are slow: computed only when sampling from a trained model, not during training. With
        # sampling.fast_eval, sampling is evaluated as during training (validation reference, no NSPDK / PGD).
        full_eval = self.sampling and not config.sampling.get('fast_eval', False)
        ref_loader = self.loaders['test'] if full_eval else self.loaders['val']
        self.eval_samples = SamplingMetrics(config.dataset, self.max_num_nodes, self.sampling, ref_loader=ref_loader,
                                            nspdk=full_eval, pgd=full_eval and config.log.get('pgd', False))
        self.val_size = config.log.n_val_samples

        self.dataset = config.dataset

    def train(self) -> None:
        print(f'The training set contains {len(self.loaders["train"])} batches '
              f'with size {self.loaders["train"].batch_size}')
        starting_time = time.time(), time.process_time()
        self.step = 0
        print('Training starts...')
        for self.epoch in range(1, self.epochs + 1):
            # TRAIN
            for batch in self.loaders['train']:
                self.step += 1
                self.fit(batch.to(self.device), train=True)
                if self.step % self.n_logging_steps == 0:
                    self.metrics.log(self.step, key='iter', times=starting_time)

            self.metrics.log(self.step, key='train', times=starting_time)

            # VAL (EMA model)
            with torch.no_grad():
                for batch in self.loaders['val']:
                    self.fit(batch.to(self.device), train=False)
                val_metrics = self.metrics.log(self.step, key='val', times=starting_time)
                # Best validation loss (EMA model), checked every epoch
                self.best_run = save_model(val_metrics['loss'], best_run=self.best_run,
                                           to_save=(self.denoiser_ema, self.opt), step=self.step, save_name='loss',
                                           meta=self.meta)

                # SAMPLE EMA MODEL
                if self.epoch % self.n_logging_epochs == 0:
                    X, A, mask, mask_adj = self.sampler(self.val_size, self.denoiser_ema, method=self.sampling_method)
                    sampling_metrics = self.eval_samples(X, A, mask, mask_adj, step=self.step, epoch=self.epoch,
                                                         ema=True, invalid=self.sampler.nan_graphs)
                    self.save_model((self.denoiser_ema, self.opt), sampling_metrics, ema=True)

    def fit(self, batch: Batch, train: bool = True):
        if train:
            self.opt.zero_grad()
            self.denoiser.train()
        # PREP
        X, A, mask = batch_to_dense(batch, max_num_nodes=self.pad_to)
        adj_mask = get_edge_mask(mask)

        # NOISING: t ~ U(0, 1) (for the 'dirichlet' prior, alpha_bar is t itself)
        alpha_bar = self.noiser.get_alpha_bar(torch.rand(X.size(0), device=self.device))
        X_noisy, A_noisy, (noised_nodes, noised_edges) = self.noiser(X, A, mask, alpha_bar)
        X_in, A_in = self.model_input(X_noisy, A_noisy, mask, alpha_bar)

        model = self.denoiser if train else self.denoiser_ema
        out = model(X_in, A_in, mask)
        out = self.to_denoiser(out, X_noisy, A_noisy, alpha_bar)

        if self.num_modes > 1:
            # each edge enters the likelihood once; with masking, only the masked elements are predicted
            edge_weight = adj_mask.triu(1)
            node_weight = mask if X.size(-1) > 1 else None
            if self.prior == 'masking':
                edge_weight = edge_weight & noised_edges
                if node_weight is not None:
                    node_weight = node_weight & noised_nodes
            loss, metrics = mode_loss(out, X, A.float(), node_weight, edge_weight, self.hyp_loss,
                                      hyp_temperature=self.hyp_temperature)
            metrics['loss'] = loss.item()
            self.optimize(loss, [metrics[name] for name in self.metric_names], train)
            return

        X_pred, A_pred = out

        X_pred = X_pred[mask]
        X_targ = X[mask]

        A_pred = A_pred[adj_mask]
        A_targ = A[adj_mask]

        if self.prior == 'masking':
            # Only the masked elements are predicted
            A_pred = A_pred[noised_edges[adj_mask]]
            A_targ = A_targ[noised_edges[adj_mask]]
            if noised_nodes is not None:
                X_pred = X_pred[noised_nodes[mask]]
                X_targ = X_targ[noised_nodes[mask]]

        if X_targ.size(-1) > 1:
            loss_x = F.cross_entropy(X_pred, X_targ)
            n, m = X_targ.size(0), A_targ.size(0)

            loss_a = F.cross_entropy(A_pred, A_targ)
            loss = (n / (m + n)) * loss_x + (m / (m + n)) * loss_a

        else:
            A_targ = A_targ[..., :1]
            loss_a = F.binary_cross_entropy(A_pred.sigmoid(), A_targ)
            loss = loss_a
            loss_x = torch.zeros(1, dtype=X_targ.dtype, device=X_targ.device)

        self.optimize(loss, [loss.item(), loss_x.item(), loss_a.item(), 0.], train)

    def to_denoiser(self, out, X_noisy, A_noisy, alpha_bar):
        """training_method 'cavity': converts the output (single- or multi-mode) to the denoiser logits, on which the
        loss is computed. Binary edges keep a single output, the logit of 'no edge'."""
        if self.training_method == 'denoiser':
            return out
        mode_logits, (x_logits, a_logits) = (out[0], out[1:]) if len(out) == 3 else (None, out)
        if X_noisy.size(-1) > 1:
            x_logits = self.noiser.convert_parametrization(x_logits, X_noisy, alpha_bar, 'node',
                                                           'cavity', 'denoiser')
        binary = a_logits.size(-1) == 1
        a_logits = self.noiser.convert_parametrization(to_class_logits(a_logits), A_noisy, alpha_bar, 'edge',
                                                       'cavity', 'denoiser')
        if binary:
            a_logits = a_logits[..., :1] - a_logits[..., 1:]
        return (x_logits, a_logits) if mode_logits is None else (mode_logits, x_logits, a_logits)

    def optimize(self, loss, to_log, train):
        if train:
            loss.backward()
            self.opt.step()
            update_ema(self.denoiser, self.denoiser_ema)
        self.metrics.step(to_log, train)

    def save_model(self, to_save, metrics, ema=False):
        """Best checkpoints on the sampling metrics (the best validation loss is saved every epoch in train)."""
        suffix = '_ema' if ema else ''
        if self.dataset in ['zinc', 'qm9', 'qm9H']:
            for name in [m for m in ('nspdk', 'fcd') if m in metrics]:   # no nspdk during training
                self.best_run = save_model(metrics[name], best_run=self.best_run, to_save=to_save,
                                           step=self.step, save_name=name + suffix, meta=self.meta)
        else:
            self.best_run = save_model(metrics['avg'], best_run=self.best_run, to_save=to_save,
                                       step=self.step, save_name='avg' + suffix, meta=self.meta)
            if 'valid' in metrics:
                self.best_run = save_model(metrics['valid'], best_run=self.best_run, to_save=to_save,
                                           step=self.step, save_name='valid' + suffix, minimize=False,
                                           meta=self.meta)


@torch.no_grad()
def update_ema(model, ema_model, ema_decay=0.999):
    for ema_param, model_param in zip(ema_model.parameters(), model.parameters()):
        ema_param.data = ema_decay * ema_param.data + (1.0 - ema_decay) * model_param.data
    # Buffer copy for Batch_Norm modules
    for ema_buffer, model_buffer in zip(ema_model.buffers(), model.buffers()):
        ema_buffer.data = model_buffer.data.clone()

