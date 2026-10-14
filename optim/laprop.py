# MIT License
#
# Source:
#   https://github.com/Z-T-WANG/LaProp-Optimizer
#
# Copyright (c) 2020 Wang, T. Zhikang

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import torch
from torch.optim import Optimizer


class LaProp(Optimizer):
    def __init__(self, params, lr=4e-4, betas=(0.9, 0.999), eps=1e-15, weight_decay=0, amsgrad=False, centered=False):

        self.steps_before_using_centered = 10

        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, amsgrad=amsgrad, centered=centered)
        super().__init__(params, defaults)

    def step(self):
        """Performs a single optimization step."""

        for group in self.param_groups:
            if not group["amsgrad"] and not group["centered"]:
                self._step_foreach(group)
                continue
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.data
                if grad.is_sparse:
                    raise RuntimeError("Adam does not support sparse gradients, please consider SparseAdam instead")
                amsgrad = group["amsgrad"]
                centered = group["centered"]

                state = self.state[p]

                # State initialization
                if len(state) == 0:
                    state["step"] = 0
                    # Exponential moving average of gradient values
                    state["exp_avg"] = torch.zeros_like(p.data)
                    # Exponential moving average of learning rates
                    state["exp_avg_lr_1"] = 0.0
                    state["exp_avg_lr_2"] = 0.0
                    # Exponential moving average of squared gradient values
                    state["exp_avg_sq"] = torch.zeros_like(p.data)
                    if centered:
                        # Exponential moving average of gradient values as calculated by beta2
                        state["exp_mean_avg_beta2"] = torch.zeros_like(p.data)
                    if amsgrad:
                        # Maintains max of all exp. moving avg. of sq. grad. values
                        state["max_exp_avg_sq"] = torch.zeros_like(p.data)

                exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
                if centered:
                    exp_mean_avg_beta2 = state["exp_mean_avg_beta2"]
                if amsgrad:
                    max_exp_avg_sq = state["max_exp_avg_sq"]
                beta1, beta2 = group["betas"]

                state["step"] += 1

                # Decay the first and second moment running average coefficient
                exp_avg_sq.mul_(beta2).addcmul_(1 - beta2, grad, grad)

                state["exp_avg_lr_1"] = state["exp_avg_lr_1"] * beta1 + (1 - beta1) * group["lr"]
                state["exp_avg_lr_2"] = state["exp_avg_lr_2"] * beta2 + (1 - beta2)

                bias_correction1 = (
                    state["exp_avg_lr_1"] / group["lr"] if group["lr"] != 0.0 else 1.0
                )  # 1 - beta1 ** state['step']
                step_size = 1 / bias_correction1

                bias_correction2 = state["exp_avg_lr_2"]
                denom = exp_avg_sq
                if centered:
                    exp_mean_avg_beta2.mul_(beta2).add_(1 - beta2, grad)
                    if state["step"] > self.steps_before_using_centered:
                        mean = exp_mean_avg_beta2**2
                        denom = denom - mean

                if amsgrad and not (centered and state["step"] <= self.steps_before_using_centered):
                    # Maintains the maximum of all (centered) 2nd moment running avg. till now
                    torch.max(max_exp_avg_sq, denom, out=max_exp_avg_sq)
                    # Use the max. for normalizing running avg. of gradient
                    denom = max_exp_avg_sq

                denom = denom.div(bias_correction2).sqrt_().add_(group["eps"])
                step_of_this_grad = grad / denom
                exp_avg.mul_(beta1).add_((1 - beta1) * group["lr"], step_of_this_grad)

                p.data.add_(-step_size, exp_avg)
                if group["weight_decay"] != 0:
                    p.data.add_(-group["weight_decay"], p.data)

    @torch.no_grad()
    def _step_foreach(self, group):
        """Same math as the per-parameter loop in :meth:`step` (non-centered, non-amsgrad),
        batched with ``torch._foreach_*`` ops to avoid ~10 kernel launches per parameter.

        Parameters are bucketed by their bias-correction state so each bucket shares the
        per-parameter scalars of the reference loop (in practice there is one bucket).
        """
        beta1, beta2 = group["betas"]
        lr, eps, weight_decay = group["lr"], group["eps"], group["weight_decay"]
        buckets = {}
        for p in group["params"]:
            if p.grad is None:
                continue
            if p.grad.is_sparse:
                raise RuntimeError("Adam does not support sparse gradients, please consider SparseAdam instead")
            state = self.state[p]
            if len(state) == 0:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(p.data)
                state["exp_avg_lr_1"] = 0.0
                state["exp_avg_lr_2"] = 0.0
                state["exp_avg_sq"] = torch.zeros_like(p.data)
            state["step"] += 1
            state["exp_avg_lr_1"] = state["exp_avg_lr_1"] * beta1 + (1 - beta1) * lr
            state["exp_avg_lr_2"] = state["exp_avg_lr_2"] * beta2 + (1 - beta2)
            key = (state["exp_avg_lr_1"], state["exp_avg_lr_2"], p.device, p.dtype)
            bucket = buckets.setdefault(key, ([], [], [], []))
            bucket[0].append(p.data)
            bucket[1].append(p.grad.data)
            bucket[2].append(state["exp_avg"])
            bucket[3].append(state["exp_avg_sq"])

        for (exp_avg_lr_1, exp_avg_lr_2, _, _), (params, grads, exp_avgs, exp_avg_sqs) in buckets.items():
            bias_correction1 = exp_avg_lr_1 / lr if lr != 0.0 else 1.0
            step_size = 1 / bias_correction1
            torch._foreach_mul_(exp_avg_sqs, beta2)
            torch._foreach_addcmul_(exp_avg_sqs, grads, grads, value=1 - beta2)
            if params[0].is_cuda:
                # On CUDA ``Tensor.div(scalar)`` multiplies by the float32 reciprocal, whereas
                # ``_foreach_div`` divides; use the reciprocal so results stay bit-identical.
                inv = (torch.tensor(1.0) / torch.tensor(exp_avg_lr_2, dtype=torch.float32)).item()
                denom = torch._foreach_mul(exp_avg_sqs, inv)
            else:
                denom = [t.div(exp_avg_lr_2) for t in exp_avg_sqs]
            torch._foreach_sqrt_(denom)
            torch._foreach_add_(denom, eps)
            step_of_this_grad = torch._foreach_div(grads, denom)
            torch._foreach_mul_(exp_avgs, beta1)
            torch._foreach_add_(exp_avgs, step_of_this_grad, alpha=(1 - beta1) * lr)
            torch._foreach_add_(params, exp_avgs, alpha=-step_size)
            if weight_decay != 0:
                torch._foreach_add_(params, params, alpha=-weight_decay)
