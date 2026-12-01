"""
Star noising (prior 'star'): each node / edge z_t lies on one of the K segments ("arms") from the barycenter u = 1 / K
of the simplex to its vertices, so that its coordinates take at most two values:
    z = m 1 + (1 - K m) e_j,    arm j = argmax z,  m = min z in [0, 1 / K]  (m = 0: the vertex e_j, 1 / K: u),
and r = 1 - K m in [0, 1] is the radius on the arm.

Forward process (shift parametrisation). Given z_1 = k, a latent w ~ N(mu(t), 1) with c = Phi^-1(1 - 1 / K):
    w > c:  arm k (the correct one),                     Phi(w) = 1 - m,             i.e. m = Phi(-w);
    w < c:  arm j drawn uniformly among the K - 1 others,  Phi(w) = (K - 1) m.
At mu = 0 the correct arm has probability 1 / K and the radius is uniform on both sides: the prior (arm uniform,
r ~ U(0, 1)) does not depend on z_1. mu(t) = -scale log(1 - t) ('cosine', mu -> infinity as t -> 1) or scale t
('linear', cut at mu = scale: the samplers' last step draws from the prediction).

Each coordinate z_b determines the latent of the class b (star_latents):
    W_b = -Phi^-1(m) if b = j (on its own arm),    W_b = Phi^-1((K - 1) m) otherwise,
both equal to c at the barycenter, and log q(z_t | z_1 = b) = mu(t) W_b + const (the constant does not depend on b):
the sufficient statistic of the input 'sufficient' is softmax(mu(t) W).

Conditional map (z_1 = k): w -> w + mu(u) - mu(s). A point on arm k moves outwards; a point on another arm slides
inwards, and if its latent crosses c, it goes through the barycenter and out on arm k.

Marginal map (star_map, map 'A'), for a prediction p (fixed during the step), elementwise. The mixture
sum_k p_k q_t(. | k) puts on arm a the weight W_a(t) = p_a pi(t) + (1 - p_a) (1 - pi(t)) / (K - 1), pi(t) = Phi(mu - c),
and the arms with p_a > 1 / K gain mass while the others lose it. In the mass coordinate tau of an arm (the mass of the
arm beyond the point, from the vertex: 0 at the vertex, W_a at the barycenter):
    - a point with tau <= W_a(u) stays on its arm, at the position with the same tau at u;
    - the innermost excess of a losing arm, tau in (W_a(u), W_a(s)], crosses: v = (tau - W_a(u)) / (W_a(s) - W_a(u)) is
      split into consecutive intervals, one per gaining arm g, of lengths proportional to its gain W_g(u) - W_g(s),
      in the order of decreasing p_g; in its interval, at the relative position v', the point lands on arm g at
      tau = W_g(s) + (1 - v') (W_g(u) - W_g(s)), the inner part freed by the arm's own mass moving outwards.
An exact pushforward of the mixture at s onto the mixture at u. With a one-hot p it is the conditional map (the
shift). The order of the intervals only changes the coupling, not the marginal.
"""
import torch
import torch.nn.functional as F
from torch.special import erfc, ndtri

from utils.func import get_edge_mask
from utils.noising import convert_parametrization, expand_noise_level, symmetrize_upper

STAR_SCHEDULES = ('cosine', 'linear')


def ndtr(x):
    """Standard normal CDF, accurate in the lower tail (torch.special.ndtr is 0 below about -8, even in float64)."""
    return 0.5 * erfc(-x * 0.7071067811865476)


S_MAX = 37.               # largest latent of the star tables: m = Phi(-37) ~ 6e-300, above the float64 underflow
M_MIN = float(ndtr(torch.tensor(-S_MAX, dtype=torch.float64)))
assert M_MIN > 0
BISECTION_STEPS = 60


def star_threshold(K):
    """c = Phi^-1(1 - 1 / K): the latent of the barycenter."""
    return float(ndtri(torch.tensor(1. - 1. / K, dtype=torch.float64)))


def star_coords(z):
    """(arm, m) of points z (..., K) of the star: arm = argmax, m = min (float64, clamped to [m_min, 1 / K], m_min the
    smallest normal number of the dtype of z: a coordinate that underflowed to 0 is put just beyond the smallest
    representable one, e.g. latent ~13 in float32)."""
    K = z.size(-1)
    m_min = max(M_MIN, torch.finfo(z.dtype).tiny) if z.dtype.is_floating_point else M_MIN
    return z.argmax(-1), z.min(-1).values.double().clamp(m_min, 1. / K)


def star_point(arm, m, K, dtype=torch.float32):
    """z = m 1 + (1 - K m) e_arm, (..., K)."""
    m = m.unsqueeze(-1)
    return (m + (1. - K * m) * F.one_hot(arm, K).to(m.dtype)).to(dtype)


def star_latents(z):
    """W (..., K) float64, the latent w of each class b: -Phi^-1(m) on its own arm, Phi^-1((K - 1) m) otherwise."""
    K = z.size(-1)
    arm, m = star_coords(z)
    w_out = ndtri(((K - 1) * m).clamp(max=1.)).unsqueeze(-1).expand(*m.shape, K)
    w_in = (-ndtri(m)).unsqueeze(-1)
    return torch.where(F.one_hot(arm, K).bool(), w_in, w_out)


def tail_mass(m, p_arm, mu, K, c):
    """Mass of the mixture sum_k p_k q(. | k) on an arm beyond the position m (from the vertex), mu = mu(t):
    p_a Phi(mu - W_in(m)) + (1 - p_a) / (K - 1) Phi(W_out(m) - mu). Increasing in m, W_a(t) at m = 1 / K."""
    w_in = -ndtri(m)
    w_out = ndtri(((K - 1) * m).clamp(max=1.))
    return p_arm * ndtr(mu - w_in) + (1. - p_arm) / (K - 1) * ndtr(w_out - mu)


def invert_tail_mass(tau, p_arm, mu, K, c):
    """m such that tail_mass(m) = tau, by bisection on the latent s = -Phi^-1(m) in [c, S_MAX] (decreasing in s)."""
    lo = torch.full_like(tau, c)
    hi = torch.full_like(tau, S_MAX)
    for _ in range(BISECTION_STEPS):
        mid = 0.5 * (lo + hi)
        right = tail_mass(ndtr(-mid), p_arm, mu, K, c) > tau
        lo = torch.where(right, mid, lo)
        hi = torch.where(right, hi, mid)
    return ndtr(-0.5 * (lo + hi)).clamp(M_MIN, 1. / K)


class NoiserStar:
    """
    Star noising (see the module docstring). Same interface as NoiserDirichlet: the noise level passed around
    (get_alpha_bar) is t itself, the denoiser gets (t, 1 - t) as two extra node features (input 'state'), and
    log_likelihood gives the sufficient statistic (input 'sufficient') and the cavity conversion. Samplers: 'sid' and
    'star_map'.
    """

    def __init__(self, timesteps, scale=1., schedule='cosine'):
        """
        Args:
            timesteps: number of sampling steps T, on the uniform grid t = 0, 1 / T, ..., 1.
            scale: mu(t) = -scale log(1 - t) ('cosine') or scale t ('linear').
            schedule: 'cosine' or 'linear'.
        """
        if schedule not in STAR_SCHEDULES:
            raise NotImplementedError(f"Unknown schedule {schedule} for the prior 'star'. Available: {STAR_SCHEDULES}")
        self.T = timesteps
        self.prior = 'star'
        self.scale = scale
        self.schedule = schedule

    def get_alpha_bar(self, t):
        """Noise level: t itself (t = 0: the prior, t = 1: data)."""
        return torch.as_tensor(t, dtype=torch.float)

    def get_mu(self, t):
        """mu(t), the mean of the latent of the data class (float64)."""
        t = torch.as_tensor(t, dtype=torch.float64)
        if self.schedule == 'linear':
            return self.scale * t
        return -self.scale * torch.log1p(-t)

    def to_noisy_classes(self, p):
        return p

    def from_noisy_classes(self, p):
        return p

    def add_noise_level(self, x, t):
        """Node input of the denoiser: the noise level (t, 1 - t) as two extra node features. t: scalar or (bs,)."""
        t = torch.as_tensor(t, dtype=x.dtype, device=x.device)
        t = t.reshape(-1, 1, 1).expand(x.size(0), x.size(1), 1)
        return torch.cat((x, t, 1 - t), dim=-1)

    def __call__(self, x, a, node_mask, t):
        """
        Samples G_t ~ q(G_t | G_1). x, a: clean graph (one-hot), node_mask: (bs, n), t: scalar or (bs,) in [0, 1).
        Returns the noisy graph (points of the star, zeros on padding, no self-loops) and (None, None).
        """
        bs = node_mask.size(0)
        mu = self.get_mu(torch.as_tensor(t, device=a.device).expand(bs)).to(a.device)
        if x.size(-1) > 1:
            x = self.sample_given(x, mu) * node_mask.unsqueeze(-1)
        a = symmetrize_upper(self.sample_given(a, mu)) * get_edge_mask(node_mask).unsqueeze(-1)
        return x, a, (None, None)

    @staticmethod
    def sample_given(z1, mu):
        """z_t ~ q(. | z_1) for one-hot z_1 (bs, ..., K), mu (bs,) float64."""
        K = z1.size(-1)
        k = z1.argmax(-1)
        w = mu.view(-1, *[1] * (k.ndim - 1)) + torch.randn(k.shape, dtype=torch.float64, device=z1.device)
        correct = w > star_threshold(K)
        m = torch.where(correct, ndtr(-w), ndtr(w) / (K - 1)).clamp(M_MIN, 1. / K)
        other = (k + torch.randint(1, K, k.shape, device=z1.device)) % K
        return star_point(torch.where(correct, k, other), m, K, z1.dtype)

    @staticmethod
    def sample_uniform(shape, K, device):
        """The prior on the star: a uniform arm and a uniform radius r = 1 - K m."""
        arm = torch.randint(K, shape, device=device)
        m = (1. - torch.rand(shape, dtype=torch.float64, device=device)) / K
        return star_point(arm, m.clamp(M_MIN, 1. / K), K)

    def sample_prior(self, node_mask, n_node_types, n_edge_types):
        """G_0 (nodes without types are left at 1)."""
        bs, n = node_mask.shape
        device = node_mask.device
        if n_node_types > 1:
            x = self.sample_uniform((bs, n), n_node_types, device) * node_mask.unsqueeze(-1)
        else:
            x = node_mask.unsqueeze(-1).float()
        a = symmetrize_upper(self.sample_uniform((bs, n, n), n_edge_types, device))
        return x, a * get_edge_mask(node_mask).unsqueeze(-1)

    def log_likelihood(self, z_t, t, kind=None):
        """log q(z_t | z_1 = b) = mu(t) W_b(z_t) up to a constant in b, (bs, ..., K). Padding elements (z_t = 0): 0."""
        mu = self.get_mu(expand_noise_level(t, z_t).double()).to(z_t.device)
        ll = mu * star_latents(z_t)
        return torch.where(z_t.sum(-1, keepdim=True) > 0, ll, torch.zeros_like(ll)).to(z_t.dtype)

    def convert_parametrization(self, logits, z_t, t, kind, source, target):
        """Denoiser <-> cavity, see NoiserDense.convert_parametrization."""
        return convert_parametrization(self, logits, z_t, t, kind, source, target)


def star_map(z_t, p_z1, noiser, s, u):
    """
    Map 'A' (module docstring): the exact transport of the mixture sum_k p_k q_s(. | k) onto sum_k p_k q_u(. | k),
    elementwise. z_t: (..., K) points of the star (zeros: padding, left as they are), p_z1: (..., K) the prediction,
    s < u: the times. Returns z_u (..., K), dtype of z_t.
    """
    K = z_t.size(-1)
    if K < 2:
        return z_t
    c = star_threshold(K)
    dev = z_t.device
    mu_s, mu_u = noiser.get_mu(s).to(dev), noiser.get_mu(u).to(dev)
    pad = z_t.sum(-1) <= 0
    arm, m = star_coords(z_t)
    p = p_z1.double().clamp_min(0)
    p = p / p.sum(-1, keepdim=True).clamp_min(1e-300)

    pi_s, pi_u = ndtr(mu_s - c), ndtr(mu_u - c)
    W_s = p * pi_s + (1. - p) / (K - 1) * (1. - pi_s)        # (..., K) arm weights at s and u
    W_u = p * pi_u + (1. - p) / (K - 1) * (1. - pi_u)

    def at(x, idx):
        return x.gather(-1, idx.unsqueeze(-1)).squeeze(-1)

    p_a, Ws_a, Wu_a = at(p, arm), at(W_s, arm), at(W_u, arm)
    tau = tail_mass(m, p_a, mu_s, K, c).clamp(max=Ws_a)

    # crossing: position v in the excess of the arm, split over the gaining arms (decreasing p)
    gain = (W_u - W_s).clamp_min(0)
    order = p.argsort(-1, descending=True)
    g = gain.gather(-1, order)
    total = g.sum(-1, keepdim=True)
    n_gain = (g > 0).sum(-1)
    cum = g.cumsum(-1) / total.clamp_min(1e-300)
    excess = Ws_a - Wu_a
    cross = (tau > Wu_a) & (excess > 0) & (n_gain > 0)
    v = ((tau - Wu_a) / excess.clamp_min(1e-300)).clamp(0, 1)
    idx = torch.minimum((cum < v.unsqueeze(-1)).sum(-1), (n_gain - 1).clamp_min(0))
    length = at(g, idx) / total.squeeze(-1).clamp_min(1e-300)
    start = at(cum, idx) - length
    v_in = ((v - start) / length.clamp_min(1e-300)).clamp(0, 1)
    dest = at(order, idx)
    tau_dest = at(W_s, dest) + (1. - v_in) * (at(W_u, dest) - at(W_s, dest))

    new_arm = torch.where(cross, dest, arm)
    new_tau = torch.where(cross, tau_dest, torch.minimum(tau, Wu_a))
    m_u = invert_tail_mass(new_tau, at(p, new_arm), mu_u, K, c)
    z_u = star_point(new_arm, m_u, K, z_t.dtype)
    return torch.where(pad.unsqueeze(-1), z_t, z_u)
