"""
Practical programming note (usage is parameter-only):
We implement the adaptive-momentum rule as a drop-in optimizer, where all extra bookkeeping is handled
internally: at each iteration we compute a layer/group-level momentum estimate
\(\tilde\beta_{k+1}^{(\ell)}=(1-\mathrm{tmp}_k^{(\ell)})^2\) from the measured variations
\(\|g_k^{(\ell)}-g_{k-1}^{(\ell)}\|\) and \(\|p_k^{(\ell)}-p_{k-1}^{(\ell)}\|\), project it to
\(\beta_{k+1}^{(\ell)}=\Pi_{[0.88,\,0.99]}(\tilde\beta_{k+1}^{(\ell)})\), and automatically update the
online calibration factor \(c_k\) when \(\beta\) hits the projection boundary. For efficiency, the
optimizer uses in-place / fused multi-tensor (foreach) updates and allocates history buffers only for
a small Top-\(K\) subset of large tensors to reduce overhead. Crucially, calling the method requires
no training-loop changes: users only swap the optimizer class and tune a few hyperparameters
(e.g., warmup_epochs, warmup_beta, stats_k, c0, c_shrink, c_grow, and the projection bounds), while
initialization (prev_step becomes a no-op after the first call), state management, and online
calibration are handled automatically.
"""












import math
import torch
import copy
import time 
from torch.optim.optimizer import Optimizer


class ASIGNSGD(Optimizer):
    def __init__(self,params,lr, weight_decay, theta, zeta):
        defaults = dict(lr = lr, weight_decay=weight_decay, theta=theta,zeta = zeta)
        super(ASIGNSGD,self).__init__(params,defaults)
    
    def prev_step(self):
        for group in self.param_groups:
           for p in group['params']:
             state = self.state[p]
             if (len(state)==0):
                    state['step'] = 0
                    state['x'] = p.data.clone()
                    state['update'] = torch.zeros_like(p.data)
                    state['m']= torch.zeros_like(p.data)
             p.data = state['x'] + group['zeta']*state['update']
             
             
    def step(self,closure=None):
       loss = None
       if closure is not None:
            loss = closure()
       for group in self.param_groups:
           for p in group['params']:
               if p.grad is None:
                  continue
                                
               grad = p.grad.data
               state = self.state[p]
               if group['weight_decay']!=0:
                   grad.add_(state['x'], alpha = group['weight_decay'])
               
               theta = group['theta']
               state['m'] = theta*state['m'] + (1-theta)*grad
               state['update'] = -group['lr']*torch.sign(state['m'])
               p.data = state['x'] + state['update']
               state['x'] = p.data.clone()
       return loss        
       
    def change_lr(self,decay):
        for group in self.param_groups:
               group['lr']*=decay

class SHB(Optimizer):
    def __init__(self,params,lr, weight_decay, theta):
        defaults = dict(lr = lr, weight_decay=weight_decay, theta=theta)
        super(SHB,self).__init__(params,defaults)
    
    def prev_step(self):
        for group in self.param_groups:
           for p in group['params']:
             state = self.state[p]
             if (len(state)==0):
                    state['step'] = 0
                    state['x'] = p.data.clone()
                    state['update'] = torch.zeros_like(p.data)
                    state['m']= torch.zeros_like(p.data)
             p.data = state['x'] + group['theta']*state['update']
             
             
    def step(self,closure=None):
       loss = None
       if closure is not None:
            loss = closure()
       for group in self.param_groups:
           for p in group['params']:
               if p.grad is None:
                  continue
                                
               grad = p.grad.data
               state = self.state[p]
               if group['weight_decay']!=0:
                   grad.add_(state['x'], alpha = group['weight_decay'])
               
               theta = group['theta']
               state['m'] = theta*state['m'] + grad
               state['update'] = -group['lr']*state['m']
               p.data = state['x'] + state['update']
               state['x'] = p.data.clone()
       return loss        
       
    def change_lr(self,decay):
        for group in self.param_groups:
               group['lr']*=decay

class QHM(Optimizer):
    def __init__(self, params, lr, weight_decay, theta, zeta):
        defaults = dict(lr = lr, weight_decay=weight_decay, theta=theta,zeta = zeta)
        super(QHM,self).__init__(params,defaults)
    
    def prev_step(self):
        for group in self.param_groups:
           for p in group['params']:
             state = self.state[p]
             if (len(state)==0):
                    state['step'] = 0
                    state['x'] = p.data.clone()
                    state['update'] = torch.zeros_like(p.data)
                    state['m']= torch.zeros_like(p.data)
             p.data = state['x'] + group['zeta']*state['update']
             
             
    def step(self,closure=None):
       loss = None
       if closure is not None:
            loss = closure()
       for group in self.param_groups:
           for p in group['params']:
               if p.grad is None:
                  continue
                                
               grad = p.grad.data
               state = self.state[p]
               if group['weight_decay']!=0:
                   grad.add_(state['x'], alpha = group['weight_decay'])
               
               theta = group['theta']
               zeta = group['zeta']
               state['m'] = theta*state['m'] + (1-theta)*grad
               state['update'] = -group['lr']*(zeta*state['m']+ (1-zeta)*grad)
               p.data = state['x'] + state['update']
               state['x'] = p.data.clone()
       return loss        
       
    def change_lr(self,decay):
        for group in self.param_groups:
               group['lr']*=decay









class QHMAdam(Optimizer):
    """
    QHM-Adam (QHM numerator + Adam denominator)

    theta: beta1 (1st moment decay)
    zeta : beta2 (2nd moment decay)
    nu   : QHM mixing coefficient (was your old "zeta" in QHM)
    """

    def __init__(self, params, lr, weight_decay,
                 theta=0.9, zeta=0.999, nu=0.7, eps=1e-8,
                 bias_correction=True):
        defaults = dict(lr=lr, weight_decay=weight_decay,
                        theta=theta, zeta=zeta, nu=nu,
                        eps=eps, bias_correction=bias_correction)
        super(QHMAdam, self).__init__(params, defaults)

    def _init_state(self, p):
        state = self.state[p]
        if len(state) == 0:
            state['step'] = 0
            state['x'] = p.data.clone()
            state['update'] = torch.zeros_like(p.data)
            state['m'] = torch.zeros_like(p.data)  # 1st moment
            state['v'] = torch.zeros_like(p.data)  # 2nd moment
        return state

    def prev_step(self):
        # evaluate gradient at x + nu * update (optional, your original style)
        for group in self.param_groups:
            nu = group['nu']
            for p in group['params']:
                state = self._init_state(p)
                p.data = state['x'] + nu * state['update']

    def step(self, closure=None):
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            lr = group['lr']
            wd = group['weight_decay']
            theta = group['theta']   # beta1
            zeta = group['zeta']     # beta2
            nu = group['nu']         # QHM mixing
            eps = group['eps']
            bc = group['bias_correction']

            for p in group['params']:
                if p.grad is None:
                    continue

                grad = p.grad.data
                state = self._init_state(p)

                state['step'] += 1
                t = state['step']

                # coupled weight decay (same style as your QHM code)
                if wd != 0:
                    grad.add_(state['x'], alpha=wd)

                # moments
                state['m'] = theta * state['m'] + (1 - theta) * grad
                state['v'] = zeta  * state['v'] + (1 - zeta)  * (grad * grad)

                if bc:
                    m_hat = state['m'] / (1.0 - (theta ** t))
                    v_hat = state['v'] / (1.0 - (zeta  ** t))
                else:
                    m_hat = state['m']
                    v_hat = state['v']

                # QHM-style numerator
                num = (1.0 - nu) * grad + nu * m_hat
                denom = v_hat.sqrt().add_(eps)

                state['update'] = -lr * (num / denom)

                # update around base x
                p.data = state['x'] + state['update']
                state['x'] = p.data.clone()

        return loss

    def change_lr(self, decay):
        for group in self.param_groups:
            group['lr'] *= decay






class ASHB(Optimizer):
    """
    ASHB (fast engineering version):

    - prev_step(): init only, then no-op (critical if train loop calls prev_step every iter)
    - beta computed from (dg, dp) norms estimated on Top-K largest tensors in each param_group
      (stats_k controls K; set stats_k=0 to fall back to full stats, but will be slower)
    - update uses SGDM-style in-place:
        m <- beta*m + grad (+ wd*param)
        param <- param - lr*m
    - For stats tensors, keep:
        grad_prev, update (p_k), update_prev (p_{k-1})
      to compute dg, dp next iteration
    - Global calibration c_k updated once per step based on boundary hits.
    """

    def __init__(
        self,
        params,
        lr,
        weight_decay=5e-4,
        eps=1e-12,
        verbose=False,
        warmup_epochs=1,
        warmup_beta=0.9,
        beta_min=0.895,
        beta_max=0.99,
        c0=1.0,
        c_shrink=0.25,
        c_grow=4.0,
        stats_k=4,              # Top-K largest tensors per group for stats; 0 => full stats (slow)
        stats_min_numel=4096,   # ignore very small tensors in stats selection
    ):
        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            eps=eps,
            verbose=verbose,
            warmup_epochs=warmup_epochs,
            warmup_beta=warmup_beta,
            beta_min=beta_min,
            beta_max=beta_max,
            c0=c0,
            c_shrink=c_shrink,
            c_grow=c_grow,
            stats_k=stats_k,
            stats_min_numel=stats_min_numel,
        )
        super().__init__(params, defaults)

        for group in self.param_groups:
            group.setdefault("_global_step", 0)
            group.setdefault("_steps_per_epoch", None)
            group.setdefault("_warmup_steps", None)
            group.setdefault("_inited", False)
            group.setdefault("_stats_params", None)  # list of params used for stats

        if len(self.param_groups) > 0:
            self.param_groups[0].setdefault("_c_global", float(c0))

    @staticmethod
    def _try_infer_steps_per_epoch_from_main():
        try:
            import __main__
        except Exception:
            return None
        args = getattr(__main__, "args", None)
        if args is None:
            return None
        total_epochs = getattr(args, "epoch", None)
        max_iter = getattr(args, "max_iter", None)
        if total_epochs is None or max_iter is None:
            return None
        try:
            total_epochs = int(total_epochs)
            max_iter = int(max_iter)
        except Exception:
            return None
        if total_epochs <= 0 or max_iter <= 0:
            return None
        steps_per_epoch = int((max_iter / float(total_epochs)) + 0.5)
        return max(1, steps_per_epoch)

    @torch.no_grad()
    def prev_step(self):
        # IMPORTANT: init only, then no-op (huge speedup if prev_step called every iter)
        for group in self.param_groups:
            if group.get("_inited", False):
                continue

            for p in group["params"]:
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["m"] = torch.zeros_like(p.data)

                    # These are only needed for stats tensors; we still create lazily
                    # to avoid doubling memory on the whole model.
                    state["_has_stats_buf"] = False
                    state["beta"] = 0.0

            group["_inited"] = True

    def _ensure_stats_buffers(self, p):
        state = self.state[p]
        if state.get("_has_stats_buf", False):
            return
        state["grad_prev"] = torch.zeros_like(p.data)
        state["update"] = torch.zeros_like(p.data)       # p_k
        state["update_prev"] = torch.zeros_like(p.data)  # p_{k-1}
        state["_has_stats_buf"] = True

    def _select_stats_params(self, group):
        stats_k = int(group.get("stats_k", 4))
        min_numel = int(group.get("stats_min_numel", 4096))

        if stats_k <= 0:
            return None  # full stats mode

        # pick Top-K by numel, ignoring tiny tensors
        candidates = [p for p in group["params"] if p.requires_grad and p.numel() >= min_numel]
        if len(candidates) == 0:
            # fallback: just take first few params
            candidates = [p for p in group["params"] if p.requires_grad]

        candidates.sort(key=lambda x: x.numel(), reverse=True)
        picked = candidates[: min(stats_k, len(candidates))]

        # allocate stats buffers for picked params
        for p in picked:
            self._ensure_stats_buffers(p)

        return picked

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        # global c_k
        c_k = float(self.param_groups[0].get("_c_global", self.param_groups[0].get("c0", 1e-2)))
        any_hit_min = False
        any_hit_max = False
        any_adapt = False

        for group in self.param_groups:
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            eps = float(group["eps"])
            verbose = bool(group.get("verbose", False))

            warmup_epochs = int(group.get("warmup_epochs", 20))
            warmup_beta = float(group.get("warmup_beta", 0.9))
            beta_min = float(group.get("beta_min", 0.85))
            beta_max = float(group.get("beta_max", 0.999))

            c_shrink = float(group.get("c_shrink", 0.25))
            c_grow = float(group.get("c_grow", 4.0))

            gstep = int(group.get("_global_step", 0))

            # infer warmup_steps
            if group.get("_warmup_steps", None) is None:
                spe = group.get("_steps_per_epoch", None)
                if spe is None:
                    spe = self._try_infer_steps_per_epoch_from_main()
                    group["_steps_per_epoch"] = spe
                group["_warmup_steps"] = int(warmup_epochs * int(spe)) if spe is not None else int(warmup_epochs)

            warmup_steps = int(group.get("_warmup_steps", warmup_epochs))
            in_warmup = (gstep < warmup_steps)

            # stats params selection (cached)
            if group.get("_stats_params", None) is None:
                group["_stats_params"] = self._select_stats_params(group)

            stats_params = group["_stats_params"]  # None => full stats

            # ---- 1) compute beta from stats (fast) ----
            if in_warmup:
                beta_t = None
                beta = float(torch.tensor(warmup_beta).clamp(beta_min, beta_max).item())
            else:
                any_adapt = True
                gdiff_sq = None
                pdiff_sq = None

                if stats_params is None:
                    # FULL stats (slow): over all tensors with grad
                    iterable = (p for p in group["params"] if p.grad is not None)
                    for p in iterable:
                        state = self.state[p]
                        if len(state) == 0:
                            state["step"] = 0
                            state["m"] = torch.zeros_like(p.data)
                            state["_has_stats_buf"] = False
                            state["beta"] = 0.0

                        # allocate stats buf on-demand (full stats needs it)
                        self._ensure_stats_buffers(p)

                        g = p.grad.data
                        dg = g - state["grad_prev"]
                        dp = state["update"] - state["update_prev"]

                        if gdiff_sq is None:
                            gdiff_sq = dg.new_zeros(())
                            pdiff_sq = dg.new_zeros(())
                        gdiff_sq += dg.pow(2).sum()
                        pdiff_sq += dp.pow(2).sum()
                else:
                    # SUBSET stats (fast): only Top-K big tensors
                    for p in stats_params:
                        if p.grad is None:
                            continue
                        state = self.state[p]
                        g = p.grad.data
                        dg = g - state["grad_prev"]
                        dp = state["update"] - state["update_prev"]

                        if gdiff_sq is None:
                            gdiff_sq = dg.new_zeros(())
                            pdiff_sq = dg.new_zeros(())
                        gdiff_sq += dg.pow(2).sum()
                        pdiff_sq += dp.pow(2).sum()

                if gdiff_sq is None or pdiff_sq is None:
                    beta = float(torch.tensor(warmup_beta).clamp(beta_min, beta_max).item())
                else:
                    g_diff = torch.sqrt(gdiff_sq)
                    p_diff = torch.sqrt(pdiff_sq)
                    if (g_diff.item() <= 0.0) or (p_diff.item() <= 0.0) or (lr <= 0.0) or (c_k <= 0.0):
                        beta = float(torch.tensor(warmup_beta).clamp(beta_min, beta_max).item())
                    else:
                        tmp = torch.sqrt(g_diff.new_tensor(c_k) * g_diff.new_tensor(lr) * (g_diff / (p_diff + eps)))
                        beta_t = torch.clamp((1.0 - tmp).pow(2), min=beta_min, max=beta_max)
                        beta = float(beta_t.item())

                        if beta <= beta_min + 1e-12:
                            any_hit_min = True
                        elif beta >= beta_max - 1e-12:
                            any_hit_max = True

            # ---- 2) apply SGDM-style update on ALL params (fast) ----
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["m"] = torch.zeros_like(p.data)
                    state["_has_stats_buf"] = False
                    state["beta"] = 0.0

                m = state["m"]
                g = p.grad.data

                # m <- beta*m + g (+ wd*p)
                m.mul_(beta).add_(g, alpha=1.0)
                if wd != 0.0:
                    m.add_(p.data, alpha=wd)

                # p <- p - lr*m
                p.data.add_(m, alpha=-lr)

                state["beta"] = beta
                state["step"] += 1

            # ---- 3) update stats buffers ONLY for stats tensors ----
            if stats_params is None:
                # full stats: update buffers for all tensors with grad
                iterable = (p for p in group["params"] if p.grad is not None)
            else:
                iterable = (p for p in stats_params if p.grad is not None)

            for p in iterable:
                state = self.state[p]
                self._ensure_stats_buffers(p)

                # shift update history: update_prev <- update
                state["update_prev"].copy_(state["update"])
                # current update p_{k+1} = -lr * m_{k+1}
                state["update"].copy_(state["m"]).mul_(-lr)

                # grad_prev <- g_k
                state["grad_prev"].copy_(p.grad.data)

            group["_global_step"] = gstep + 1

            if verbose:
                tag = "WARMUP" if in_warmup else "ADAPT"
                kinfo = "FULL" if stats_params is None else f"TopK={len(stats_params)}"
                print(f"[ASHB {tag} {kinfo}] beta={beta:.6f} c_k={c_k:.3e} gstep={gstep}")

        # ---- 4) update global c_{k+1} once ----
        if any_adapt:
            if any_hit_min:
                c_k = float(self.param_groups[0].get("c_shrink", 0.25)) * c_k
            elif any_hit_max:
                c_k = float(self.param_groups[0].get("c_grow", 4.0)) * c_k

        for group in self.param_groups:
            group["_c_global"] = float(c_k)

        return loss

    def change_lr(self, decay):
        for group in self.param_groups:
            group["lr"] *= decay






 


 
class Ada2m(Optimizer):
    """
    Ada2M in *AdamW form* (engineering-friendly reference implementation)

    Key properties:
    - AdamW-style decoupled weight decay: p <- p * (1 - lr*wd)
    - Adam moments:
        m <- beta*m + (1-beta)*g
        v <- zeta*v + (1-zeta)*g^2
      with bias correction (supports time-varying beta via cumulative product)
    - beta computed from ||dg|| and ||dp|| using Top-K largest tensors per group (optional)
    - Stats buffers only allocated for stats tensors:
        grad_prev, update (delta_p_grad), update_prev
      where update stores *gradient step displacement only* (excluding weight decay).
    - Global calibration c_k updated once per step based on boundary hits.
    """

    def __init__(
        self,
        params,
        lr,
        weight_decay=5e-4,
        eps=1e-8,
        zeta=0.999,                 # AdamW zeta (formerly beta2)
        verbose=False,
        warmup_epochs=1,
        warmup_beta=0.9,            # warmup beta (formerly beta1)
        beta_min=0.5,
        beta_max=0.99,
        c0=1.0,
        c_shrink=0.25,
        c_grow=4.0,
        stats_k=4,                  # Top-K tensors per group for stats; 0 => full stats (slow)
        stats_min_numel=4096,       # ignore very small tensors in stats selection
        state_dtype=torch.float32,  # keep optimizer state in fp32 by default
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid lr: {lr}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay: {weight_decay}")
        if eps <= 0.0:
            raise ValueError(f"Invalid eps: {eps}")
        if not (0.0 < zeta < 1.0):
            raise ValueError(f"Invalid zeta: {zeta}")

        defaults = dict(
            lr=float(lr),
            weight_decay=float(weight_decay),
            eps=float(eps),
            zeta=float(zeta),
            verbose=bool(verbose),
            warmup_epochs=int(warmup_epochs),
            warmup_beta=float(warmup_beta),
            beta_min=float(beta_min),
            beta_max=float(beta_max),
            c0=float(c0),
            c_shrink=float(c_shrink),
            c_grow=float(c_grow),
            stats_k=int(stats_k),
            stats_min_numel=int(stats_min_numel),
            state_dtype=state_dtype,
        )
        super().__init__(params, defaults)

        for group in self.param_groups:
            group.setdefault("_global_step", 0)
            group.setdefault("_steps_per_epoch", None)
            group.setdefault("_warmup_steps", None)
            group.setdefault("_inited", False)
            group.setdefault("_stats_params", None)

            # cumulative products for bias correction (group-level)
            group.setdefault("_beta_prod", 1.0)
            group.setdefault("_zeta_prod", 1.0)

        # global c_k stored in param_groups[0] so it appears in state_dict
        if len(self.param_groups) > 0:
            self.param_groups[0].setdefault("_c_global", float(c0))

    @staticmethod
    def _try_infer_steps_per_epoch_from_main():
        try:
            import __main__
        except Exception:
            return None
        args = getattr(__main__, "args", None)
        if args is None:
            return None
        total_epochs = getattr(args, "epoch", None)
        max_iter = getattr(args, "max_iter", None)
        if total_epochs is None or max_iter is None:
            return None
        try:
            total_epochs = int(total_epochs)
            max_iter = int(max_iter)
        except Exception:
            return None
        if total_epochs <= 0 or max_iter <= 0:
            return None
        steps_per_epoch = int((max_iter / float(total_epochs)) + 0.5)
        return max(1, steps_per_epoch)

    def _ensure_state(self, p, state_dtype):
        state = self.state[p]
        if len(state) != 0:
            return

        dev = p.data.device
        state["step"] = 0
        state["m"] = torch.zeros_like(p.data, device=dev, dtype=state_dtype)
        state["v"] = torch.zeros_like(p.data, device=dev, dtype=state_dtype)
        state["_has_stats_buf"] = False
        state["beta"] = 0.0  # store current beta

    def _ensure_stats_buffers(self, p, state_dtype):
        state = self.state[p]
        if state.get("_has_stats_buf", False):
            return
        dev = p.data.device
        state["grad_prev"] = torch.zeros_like(p.data, device=dev, dtype=state_dtype)
        state["update"] = torch.zeros_like(p.data, device=dev, dtype=state_dtype)       # delta_p_grad (k)
        state["update_prev"] = torch.zeros_like(p.data, device=dev, dtype=state_dtype)  # delta_p_grad (k-1)
        state["_has_stats_buf"] = True

    def _select_stats_params(self, group):
        stats_k = int(group.get("stats_k", 4))
        min_numel = int(group.get("stats_min_numel", 4096))

        if stats_k <= 0:
            return None  # full stats

        candidates = [p for p in group["params"] if p.requires_grad and p.numel() >= min_numel]
        if len(candidates) == 0:
            candidates = [p for p in group["params"] if p.requires_grad]

        candidates.sort(key=lambda x: x.numel(), reverse=True)
        picked = candidates[: min(stats_k, len(candidates))]

        state_dtype = group.get("state_dtype", torch.float32)
        for p in picked:
            self._ensure_state(p, state_dtype)
            self._ensure_stats_buffers(p, state_dtype)
        return picked

    @torch.no_grad()
    def prev_step(self):
        # init-only, then no-op
        for group in self.param_groups:
            if group.get("_inited", False):
                continue
            state_dtype = group.get("state_dtype", torch.float32)
            for p in group["params"]:
                if not p.requires_grad:
                    continue
                self._ensure_state(p, state_dtype)
            group["_inited"] = True

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        # global c_k
        c_k = float(self.param_groups[0].get("_c_global", self.param_groups[0].get("c0", 1.0)))

        any_hit_min = False
        any_hit_max = False
        any_adapt = False

        for group in self.param_groups:
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            eps = float(group["eps"])
            zeta = float(group.get("zeta", 0.999))
            verbose = bool(group.get("verbose", False))

            warmup_epochs = int(group.get("warmup_epochs", 1))
            warmup_beta = float(group.get("warmup_beta", 0.9))
            beta_min = float(group.get("beta_min", 0.88))
            beta_max = float(group.get("beta_max", 0.99))

            c_shrink = float(group.get("c_shrink", 0.25))
            c_grow = float(group.get("c_grow", 4.0))

            state_dtype = group.get("state_dtype", torch.float32)

            gstep = int(group.get("_global_step", 0))

            # infer warmup_steps
            if group.get("_warmup_steps", None) is None:
                spe = group.get("_steps_per_epoch", None)
                if spe is None:
                    spe = self._try_infer_steps_per_epoch_from_main()
                    group["_steps_per_epoch"] = spe
                group["_warmup_steps"] = int(warmup_epochs * int(spe)) if spe is not None else int(warmup_epochs)

            warmup_steps = int(group.get("_warmup_steps", warmup_epochs))
            in_warmup = (gstep < warmup_steps)

            # stats params (cached)
            if group.get("_stats_params", None) is None:
                group["_stats_params"] = self._select_stats_params(group)
            stats_params = group["_stats_params"]  # None => full stats

            # -------- 1) compute beta (your Ada2M rule) --------
            if in_warmup:
                beta = float(torch.tensor(warmup_beta).clamp(beta_min, beta_max).item())
            else:
                any_adapt = True
                gdiff_sq = None
                pdiff_sq = None

                if stats_params is None:
                    iterable = (p for p in group["params"] if p.grad is not None)
                else:
                    iterable = (p for p in stats_params if p.grad is not None)

                for p in iterable:
                    if p.grad is None:
                        continue
                    if p.grad.is_sparse:
                        raise RuntimeError("Ada2mAdamW does not support sparse gradients.")

                    self._ensure_state(p, state_dtype)
                    self._ensure_stats_buffers(p, state_dtype)
                    state = self.state[p]

                    g = p.grad.data.to(dtype=state_dtype)
                    dg = g - state["grad_prev"]
                    dp = state["update"] - state["update_prev"]  # both are delta_p_grad

                    if gdiff_sq is None:
                        gdiff_sq = dg.new_zeros(())
                        pdiff_sq = dg.new_zeros(())
                    gdiff_sq += dg.pow(2).sum()
                    pdiff_sq += dp.pow(2).sum()

                if gdiff_sq is None or pdiff_sq is None:
                    beta = float(torch.tensor(warmup_beta).clamp(beta_min, beta_max).item())
                else:
                    g_diff = torch.sqrt(gdiff_sq)
                    p_diff = torch.sqrt(pdiff_sq)
                    if (g_diff.item() <= 0.0) or (p_diff.item() <= 0.0) or (lr <= 0.0) or (c_k <= 0.0):
                        beta = float(torch.tensor(warmup_beta).clamp(beta_min, beta_max).item())
                    else:
                        tmp = torch.sqrt(g_diff.new_tensor(c_k) * g_diff.new_tensor(lr) * (g_diff / (p_diff + eps)))
                        beta_t = torch.clamp((1.0 - tmp).pow(2), min=beta_min, max=beta_max)
                        beta = float(beta_t.item())

                        if beta <= beta_min + 1e-12:
                            any_hit_min = True
                        elif beta >= beta_max - 1e-12:
                            any_hit_max = True

            # -------- 2) AdamW update --------
            # update bias-correction accumulators (group-level)
            beta_prod = float(group.get("_beta_prod", 1.0)) * float(beta)
            zeta_prod = float(group.get("_zeta_prod", 1.0)) * float(zeta)
            group["_beta_prod"] = beta_prod
            group["_zeta_prod"] = zeta_prod

            bc_beta = 1.0 - beta_prod
            bc_zeta = 1.0 - zeta_prod
            if bc_beta <= 0.0:
                bc_beta = 1e-16
            if bc_zeta <= 0.0:
                bc_zeta = 1e-16
            inv_sqrt_bc_zeta = 1.0 / math.sqrt(bc_zeta)

            # main loop
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise RuntimeError("Ada2mAdamW does not support sparse gradients.")

                self._ensure_state(p, state_dtype)
                state = self.state[p]
                g = p.grad.data.to(dtype=state_dtype)

                # AdamW decoupled weight decay: p <- p * (1 - lr*wd)
                if wd != 0.0:
                    p.data.mul_(1.0 - lr * wd)

                m = state["m"]
                v = state["v"]

                # m <- beta*m + (1-beta)*g
                m.mul_(beta).add_(g, alpha=(1.0 - beta))
                # v <- zeta*v + (1-zeta)*g^2
                v.mul_(zeta).addcmul_(g, g, value=(1.0 - zeta))

                # bias-corrected step
                denom = v.sqrt().mul_(inv_sqrt_bc_zeta).add_(eps)
                step_dir = m.div(bc_beta).div_(denom)

                p.data.add_(step_dir.to(dtype=p.data.dtype), alpha=-lr)

                state["step"] += 1
                state["beta"] = float(beta)

            # -------- 3) update stats buffers only for stats tensors --------
            if stats_params is None:
                iterable = (p for p in group["params"] if p.grad is not None)
            else:
                iterable = (p for p in stats_params if p.grad is not None)

            for p in iterable:
                if p.grad is None:
                    continue
                self._ensure_state(p, state_dtype)
                self._ensure_stats_buffers(p, state_dtype)
                state = self.state[p]

                state["update_prev"].copy_(state["update"])

                # store *gradient step displacement only* (exclude weight decay)
                g = p.grad.data.to(dtype=state_dtype)
                m = state["m"]
                v = state["v"]
                denom = v.sqrt().mul_(inv_sqrt_bc_zeta).add_(eps)
                step_dir = m.div(bc_beta).div_(denom)

                state["update"].copy_(step_dir).mul_(-lr)
                state["grad_prev"].copy_(g)

            group["_global_step"] = gstep + 1

            if verbose:
                tag = "WARMUP" if in_warmup else "ADAPT"
                kinfo = "FULL" if stats_params is None else f"TopK={len(stats_params)}"
                print(f"[Ada2mAdamW {tag} {kinfo}] beta={beta:.6f} zeta={zeta:.6f} c_k={c_k:.3e} gstep={gstep}")

        # -------- 4) update global c_{k+1} once --------
        if any_adapt:
            if any_hit_min:
                c_k = float(self.param_groups[0].get("c_shrink", 0.25)) * c_k
            elif any_hit_max:
                c_k = float(self.param_groups[0].get("c_grow", 4.0)) * c_k

        for group in self.param_groups:
            group["_c_global"] = float(c_k)

        return loss

    def change_lr(self, decay):
        for group in self.param_groups:
            group["lr"] *= decay
