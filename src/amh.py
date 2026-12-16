"""Reconstructed AMH implementation from the reported update equations."""
import torch

class AMH(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-4, rho=0.995, beta=0.9, eps=1e-8, weight_decay=1e-4):
        if lr <= 0 or eps <= 0 or not 0 <= rho < 1 or not 0 <= beta < 1 or weight_decay < 0:
            raise ValueError('Invalid optimizer hyperparameters')
        super().__init__(params, dict(lr=lr, rho=rho, beta=beta, eps=eps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                g = p.grad
                if g.is_sparse:
                    raise RuntimeError('Sparse gradients are unsupported')
                g = g.add(p, alpha=group['weight_decay'])
                s = self.state[p]
                if not s:
                    s['v'] = torch.zeros_like(p)
                    s['m'] = torch.zeros_like(p)
                v, m = s['v'], s['m']
                v.mul_(group['rho']).addcmul_(g, g, value=1-group['rho'])
                m.mul_(group['beta']).addcdiv_(g, v.sqrt().add_(group['eps']))
                p.add_(m, alpha=-group['lr'])
        return loss
