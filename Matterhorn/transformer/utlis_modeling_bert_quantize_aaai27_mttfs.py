# coding=utf-8
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn as nn
import logging
import math
import time
import matplotlib.pyplot as plt
import numpy as np

k_scaling = 0
Time_step = 16
I_max = 7
SPARSE_THRESHOLD_SIGNED = 0   
SPARSE_THRESHOLD_UNSIGNED = 0  


def mttfs(input_tensor, alpha, T):
    """
    Multi-Time-Step Time-to-First-Spike encoding.
    
    Args:
        input_tensor: Input tensor of shape (*)
        alpha: Scaling factor for thresholds
        T: Number of time steps
    
    Returns:
        output: Spike train tensor of shape (*, T)
    """
    thresholds = []
    for k in range(T):
        theta_t_k = alpha * (T / 2 - 1 - k)
        thresholds.append(theta_t_k)

    thresholds_tensor = torch.tensor(thresholds, device=input_tensor.device, dtype=input_tensor.dtype)

    output = torch.zeros(*input_tensor.shape, T, device=input_tensor.device, dtype=input_tensor.dtype)
    output[..., T - 1] = 1.0
    assigned = torch.zeros_like(input_tensor, dtype=torch.bool)
    
    for k in range(T):
        mask = (input_tensor >= thresholds_tensor[k]) & (~assigned)
        output[..., T - 1] = torch.where(mask, torch.zeros_like(input_tensor), output[..., T - 1])
        output[..., k] = torch.where(mask, torch.ones_like(input_tensor), output[..., k])
        assigned = assigned | mask
    
    #spike_time_recovered = output.argmax(dim=-1)
    
    return  output

def mttfs_a(input_tensor, alpha, T):
    """
    Multi-Time-Step Time-to-First-Spike encoding.
    
    Args:
        input_tensor: Input tensor of shape (*)
        alpha: Scaling factor for thresholds
        T: Number of time steps
    
    Returns:
        output: Spike train tensor of shape (*, T)
    """
    thresholds = []
    for k in range(T):
        theta_t_k = alpha * (T - 1 - k)
        thresholds.append(theta_t_k)

    thresholds_tensor = torch.tensor(thresholds, device=input_tensor.device, dtype=input_tensor.dtype)

    output = torch.zeros(*input_tensor.shape, T, device=input_tensor.device, dtype=input_tensor.dtype)
    output[..., T - 1] = 1.0
    assigned = torch.zeros_like(input_tensor, dtype=torch.bool)
    
    for k in range(T):
        mask = (input_tensor >= thresholds_tensor[k]) & (~assigned)
        output[..., T - 1] = torch.where(mask, torch.zeros_like(input_tensor), output[..., T - 1])
        output[..., k] = torch.where(mask, torch.ones_like(input_tensor), output[..., k])
        assigned = assigned | mask
    
    #spike_time_recovered = output.argmax(dim=-1)
    
    return  output

class QWDistributionCollector:
    def __init__(self, min_val=-8, max_val=7, name="default"):
        self.min_val = min_val
        self.max_val = max_val
        self.name = name
        self.reset()
    
    def reset(self):
        self.counts = np.zeros(self.max_val - self.min_val + 1, dtype=np.int64)
        self.collect_enabled = False
        self.total_samples = 0
    
    def enable(self):
        self.collect_enabled = True
    
    def disable(self):
        self.collect_enabled = False
    
    def collect(self, q_w_tensor):
        if not self.collect_enabled:
            return
        q_w_int = q_w_tensor.detach().int()
        for val in range(self.min_val, self.max_val + 1):
            count = (q_w_int == val).sum().item()
            self.counts[val - self.min_val] += count
        self.total_samples += q_w_tensor.numel()
    
    def get_sparse_count(self, sparse_val=0):
        if sparse_val < self.min_val or sparse_val > self.max_val:
            return 0
        return self.counts[sparse_val - self.min_val]
    
    def save_data(self, save_path='q_w_data.npz'):
        if self.total_samples == 0:
            print("No q_w values collected!")
            return
        
        values = np.arange(self.min_val, self.max_val + 1)
        np.savez_compressed(save_path, 
                           q_w_values=values,
                           q_w_counts=self.counts,
                           total_samples=self.total_samples)
        print(f"q_w data saved to {save_path} (Total samples: {self.total_samples:,})")
        
        return values, self.counts
    
    def plot_distribution(self, save_path='q_w_distribution.png', title='q_w Distribution'):
        if self.total_samples == 0:
            print("No q_w values collected!")
            return
        
        values = np.arange(self.min_val, self.max_val + 1)
        percentages = self.counts / self.counts.sum() * 100
        
        plt.figure(figsize=(10, 6))
        plt.bar(values, percentages, width=0.8, edgecolor='black', alpha=0.7)
        
        plt.xlabel('q_w Value', fontsize=12)
        plt.ylabel('Percentage (%)', fontsize=12)
        plt.title(f'{title}\n(Total samples: {self.total_samples:,})', fontsize=14)
        plt.grid(axis='y', alpha=0.3)
        
        mean_val = np.sum(values * self.counts) / self.total_samples
        var_val = np.sum((values ** 2) * self.counts) / self.total_samples - mean_val ** 2
        std_val = np.sqrt(var_val)
        stats_text = f'Mean: {mean_val:.2f}\nStd: {std_val:.2f}\nMin: {self.min_val}\nMax: {self.max_val}'
        plt.text(0.95, 0.95, stats_text, transform=plt.gca().transAxes, 
                fontsize=10, verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.savefig(save_path.replace('.png', '.pdf'), format='pdf', bbox_inches='tight')
        print(f"Distribution plot saved to {save_path}")
        plt.close()
        
        return values, self.counts

q_w_collector = QWDistributionCollector(min_val=-8, max_val=7, name="signed")      
q_w_collector_unsigned = QWDistributionCollector(min_val=0, max_val=15, name="unsigned")  

def get_total_sparsity():
    sparse_signed = q_w_collector.get_sparse_count(SPARSE_THRESHOLD_SIGNED)
    sparse_unsigned = q_w_collector_unsigned.get_sparse_count(SPARSE_THRESHOLD_UNSIGNED)
    
    total_sparse = sparse_signed + sparse_unsigned
    total_samples = q_w_collector.total_samples + q_w_collector_unsigned.total_samples
    
    if total_samples == 0:
        return 0.0, {}
    
    sparsity_rate = total_sparse / total_samples * 100
    
    details = {
        'signed_sparse': sparse_signed,
        'signed_total': q_w_collector.total_samples,
        'signed_sparsity': sparse_signed / q_w_collector.total_samples * 100 if q_w_collector.total_samples > 0 else 0,
        'unsigned_sparse': sparse_unsigned,
        'unsigned_total': q_w_collector_unsigned.total_samples,
        'unsigned_sparsity': sparse_unsigned / q_w_collector_unsigned.total_samples * 100 if q_w_collector_unsigned.total_samples > 0 else 0,
        'total_sparse': total_sparse,
        'total_samples': total_samples,
        'total_sparsity': sparsity_rate,
    }
    
    return sparsity_rate, details

def print_sparsity_stats():
    sparsity, details = get_total_sparsity()
    print("\n" + "=" * 60)
    print("Activation Sparsity Statistics")
    print("=" * 60)
    print(f"q_w1 (signed, -8~7):   {details['signed_sparse']:,} / {details['signed_total']:,} = {details['signed_sparsity']:.2f}%  (sparse val = {SPARSE_THRESHOLD_SIGNED})")
    print(f"q_w2 (unsigned, 0~15): {details['unsigned_sparse']:,} / {details['unsigned_total']:,} = {details['unsigned_sparsity']:.2f}%  (sparse val = {SPARSE_THRESHOLD_UNSIGNED})")
    print("-" * 60)
    print(f"Total Sparsity:        {details['total_sparse']:,} / {details['total_samples']:,} = {sparsity:.2f}%")
    print("=" * 60 + "\n")
    return sparsity, details

def enable_all_collectors():
    q_w_collector.enable()
    q_w_collector_unsigned.enable()

def disable_all_collectors():
    q_w_collector.disable()
    q_w_collector_unsigned.disable()

def reset_all_collectors():
    q_w_collector.reset()
    q_w_collector_unsigned.reset()
def find_closest_power_of_two(partition):
    # power = torch.ceil(torch.log2(partition))
    # return 2 ** power
    lower_power = 2 ** math.floor(math.log2(partition))
    upper_power = 2 ** math.ceil(math.log2(partition))
    if abs(partition - lower_power) < abs(partition - upper_power):
        a = lower_power
    else:
        a = upper_power
    return a

class LearnableBias(nn.Module):
    def __init__(self, out_chn):
        super(LearnableBias, self).__init__()
        self.bias = nn.Parameter(torch.zeros(out_chn), requires_grad=True)

    def forward(self, x):
        out = x + self.bias.expand_as(x)
        return out

class ElasticQuantBinarizerSigned(torch.autograd.Function):
    """
        Modified from Learned Step-size Quantization.
        https://arxiv.org/abs/1902.08153
    """
    @staticmethod
    def forward(ctx, input, alpha, num_bits, layerwise):
        """
        :param input: input to be quantized
        :param alpha: the step size
        :param num_bits: quantization bits
        :param layerwise: rowwise quant
        :return: quantized output
        """
        if not layerwise:
            # TODO
            raise NotImplementedError
        ctx.num_bits = num_bits
        if num_bits == 32:
            return input

        if num_bits == 1:
            Qn = -1
            Qp = 1
        else:
            Qn = -2 ** (num_bits - 1)
            Qp = 2 ** (num_bits - 1) - 1

        eps = torch.tensor(0.00001).float().to(alpha.device)
        if alpha.item() == 1.0 and (not alpha.initialized):
            alpha.initialize_wrapper(input, num_bits, symmetric=True, init_method='default')
        alpha = torch.where(alpha > eps, alpha, eps)
        assert alpha > 0, 'alpha = {:.6f} becomes non-positive'.format(alpha)
        #alpha = torch.tensor(find_closest_power_of_two(alpha), dtype=float)

        grad_scale = 1.0 / math.sqrt(input.numel()) if not Qp else 1.0 / math.sqrt(input.numel() * Qp)
        ctx.save_for_backward(input, alpha)
        ctx.other = grad_scale, Qn, Qp
        #print("ttfs_needinputsize_ElasticQuantBinarizerSigned",input.shape)

        if num_bits == 1:
            q_w = input.sign()
            w_q = q_w 

        else:
            
            #V_max = Time_step/2-1

            q_w = (input / alpha).floor().clamp(Qn, Qp)
            #spiketime of 0-15, totally 16
            ttfs_spike_train = mttfs(input, alpha, Time_step)
            
            t_Imax = I_max
            if torch.max(input)>=7*alpha:
                k = k_scaling
            else:
                k=0
            time_idx = torch.arange(Time_step, device=input.device)
            time_mask = ((time_idx >= t_Imax - k) & (time_idx <= t_Imax + k)).float()  # shape: (T,)
            ttfs_spike_train = ttfs_spike_train * (1.0 - time_mask)

            all_zero_mask = (ttfs_spike_train.sum(dim=-1) == 0)  # shape: (*)
            spike_time_recovered = ttfs_spike_train.argmax(dim=-1)  # shape: (*)
            spike_time_recovered = torch.where(all_zero_mask, t_Imax, spike_time_recovered)
            output= Time_step/2 - spike_time_recovered - 1
   
            
            #print(torch.max(input),torch.min(input),torch.min(q_w),torch.max(q_w),alpha)
            if torch.max(q_w)==7:
                k= k_scaling
                q_w = torch.where(q_w.abs() <= k, 0.0, q_w)
                #print("T")
            #q_w_collector.collect(q_w)
            #print(torch.sum(q_w-output))
            #else:
                #print("F")
            zero_ratio = (q_w == -8).float().mean().item()
            #print(float(zero_ratio))
            w_q = output * alpha

        #print(alpha)
        # return w_q
        return w_q

    @staticmethod
    def backward(ctx, grad_output):
        if ctx.num_bits == 32:
            return grad_output, None, None, None

        input_, alpha = ctx.saved_tensors
        grad_scale, Qn, Qp = ctx.other
        q_w = input_ / alpha
        if torch.max(q_w)>=7:
            k = k_scaling
        else:
            k=0

        mask_deadzone = (q_w.abs() > k).float() 

        indicate_small = (q_w < Qn).float()
        indicate_big = (q_w > Qp).float()
        indicate_middle = 1.0 - indicate_small - indicate_big # this is more cpu-friendly than torch.ones(input_.shape)
        if ctx.num_bits == 1:
            grad_alpha = ((input_.sign()) * grad_output * grad_scale).sum().unsqueeze(dim=0)
        else:
            grad_alpha = ((indicate_small * Qn + indicate_big * Qp + indicate_middle * (
                    -q_w + q_w.floor())) * grad_output * grad_scale* mask_deadzone).sum().unsqueeze(dim=0)
        grad_input = indicate_middle * grad_output* mask_deadzone
        return grad_input, grad_alpha, None, None


class ElasticQuantBinarizerUnsigned(torch.autograd.Function):
    """
        Modified from Learned Step-size Quantization.
        https://arxiv.org/abs/1902.08153
    """
    @staticmethod
    def forward(ctx, input, alpha, num_bits, layerwise):
        """
        :param input: input to be quantized
        :param alpha: the step size
        :param num_bits: quantization bits
        :param layerwise: rowwise quant
        :return: quantized output
        """
        if not layerwise:
            # TODO
            raise NotImplementedError
        ctx.num_bits = num_bits
        if num_bits == 32:
            return input

        Qn = 0
        Qp = 2 ** (num_bits) - 1
        if num_bits == 1:
            input_ = input
        else:
            min_val = input.min().item()
            if min_val < 0:
                min_val = - 2 ** round(math.log2(abs(min_val)))
            elif min_val > 0:
                min_val = 2 ** round(math.log2(abs(min_val)))

            input_=input
        
        #print(torch.min(input),torch.max(input)>5)
        eps = torch.tensor(0.00001).float().to(alpha.device)
        if alpha.item() == 1.0 and (not alpha.initialized):
            alpha.initialize_wrapper(input, num_bits, symmetric=False, init_method='default')
        alpha = torch.where(alpha > eps, alpha, eps)
        assert alpha > 0, 'alpha = {:.6f} becomes non-positive'.format(alpha)
        # alpha = torch.tensor(find_closest_power_of_two(alpha), dtype=float)

        grad_scale = 1.0 / math.sqrt(input.numel() * Qp)
        ctx.save_for_backward(input_, alpha)
        ctx.other = grad_scale, Qn, Qp
        q_w = (input_ / alpha).floor().clamp(Qn, Qp)
        #print(q_w.shape,torch.max(q_w),torch.min(q_w))

        ttfs_spike_train = mttfs_a(input_, alpha, Time_step)
        spike_time_recovered = ttfs_spike_train.argmax(dim=-1)  # shape: (*)
        output= Time_step - spike_time_recovered - 1
        #print(output.shape,torch.max(output),torch.min(output))
        #print(torch.sum(output-q_w))
        

        #k=k_scaling
        if torch.max(input)>=15*alpha:
            k = k_scaling
        else:
            k=0

        #print(torch.max(q_w),torch.min(q_w))
        if torch.max(q_w)==15:
            q_w = torch.where(q_w <= k, torch.zeros_like(q_w), q_w)

        t_Imax=15
        # ttfs_spike_train = mttfs_a(input, alpha, Time_step)
        time_idx = torch.arange(Time_step, device=input.device)

        time_mask = ( time_idx >=  t_Imax-k).float()  # shape: (T,)
        #print(time_mask)
        ttfs_spike_train = ttfs_spike_train * (1.0 - time_mask)
        all_zero_mask = (ttfs_spike_train.sum(dim=-1) == 0)  # shape: (*)
        spike_time_recovered = ttfs_spike_train.argmax(dim=-1)  # shape: (*)
        spike_time_recovered = torch.where(all_zero_mask, t_Imax, spike_time_recovered)
        output= Time_step - spike_time_recovered - 1
        
        #print(torch.sum(output-q_w))

        #print(float(zero_ratio))
        # 收集 q_w2 分布 (unsigned, 0-15)
        #q_w_collector_unsigned.collect(q_w)
        w_q = output * alpha
        return w_q

    @staticmethod
    def backward(ctx, grad_output):
        if ctx.num_bits == 32:
            return grad_output, None, None, None

        input_, alpha = ctx.saved_tensors
        grad_scale, Qn, Qp = ctx.other
        q_w = input_ / alpha
        k=0
        if torch.max(q_w)>=15:
            k=k_scaling
        mask_deadzone = (q_w > k).float()
        indicate_small = (q_w < Qn).float()
        indicate_big = (q_w > Qp).float()
        indicate_middle = 1.0 - indicate_small - indicate_big   # this is more cpu-friendly than torch.ones(input_.shape)
        grad_alpha = ((indicate_small * Qn + indicate_big * Qp + indicate_middle * (
                -q_w + q_w.floor())) * grad_output * grad_scale*mask_deadzone).sum().unsqueeze(dim=0)
        grad_input = indicate_middle * grad_output* mask_deadzone
        return grad_input, grad_alpha, None, None

class AlphaInit(nn.Parameter):
    def __init__(self, tensor):
        super(AlphaInit, self).__new__(nn.Parameter, data=tensor)
        self.initialized = False

    def _initialize(self, init_tensor):
        assert not self.initialized, 'already initialized.'
        self.data.copy_(init_tensor)
        self.initialized = True

    def initialize_wrapper(self, tensor, num_bits, symmetric, init_method='default'):
        Qp = 2 ** (num_bits - 1) - 1 if symmetric else 2 ** (num_bits) - 1
        if Qp == 0:
            Qp = 1.0
        if init_method == 'default':
            init_val = 2 * tensor.abs().mean() / math.sqrt(Qp) if symmetric \
                else 4 * tensor.abs().mean() / math.sqrt(Qp)
        elif init_method == 'uniform':
            init_val = 1./(2*Qp+1) if symmetric else 1./Qp
        
        init_val = torch.tensor(find_closest_power_of_two(init_val), dtype=float)
        #print(init_val)

        self._initialize(init_val)


class BwnQuantizer(torch.autograd.Function):
    """Binary Weight Network (BWN)
     Ref: https://arxiv.org/abs/1603.05279
     """

    @staticmethod
    def forward(ctx, input, clip_val, num_bits, layerwise):
        """
        :param input: tensor to be binarized
        :return: quantized tensor
        """
        ctx.save_for_backward(input)
        if layerwise:
            s = input.size()
            m = input.norm(p=1).div(input.nelement())
            e = input.mean()
            result = (input-e).sign().mul(m.expand(s))
        else:
            n = input[0].nelement()  # W of size axb, return a vector of  ax1
            s = input.size()
            m = input.norm(1, 1, keepdim=True).div(n)
            e = input.mean()
            result = (input-e).sign().mul(m.expand(s))

        return result

    @staticmethod
    def backward(ctx, grad_output):
        """
        :param ctx: saved non-clipped full-precision tensor and clip_val
        :param grad_output: gradient ert the quantized tensor
        :return: estimated gradient wrt the full-precision tensor
        """
        grad_input = grad_output.clone()
        return grad_input, None, None, None


def act_quant_fn(input, clip_val, num_bits, symmetric, quant_method, layerwise):
    if num_bits == 32:
        return input
    # elif quant_method == "bwn" and num_bits == 1:
    #     quant_fn = BwnQuantizer
    elif quant_method == "elastic" and num_bits >= 1 and symmetric:
        quant_fn = ElasticQuantBinarizerSigned
    elif quant_method == "elastic" and num_bits >= 1 and not symmetric:
        quant_fn = ElasticQuantBinarizerUnsigned
    else:
        raise ValueError("Unknownquant_method")

    input = quant_fn.apply(input, clip_val, num_bits, layerwise)

    return input


def act_quant_fn_spike_train(input, clip_val, num_bits, symmetric, quant_method, layerwise):

    if num_bits == 32:
        return None, None, symmetric
    
    alpha = clip_val
    eps = torch.tensor(0.00001).float().to(alpha.device)
    if alpha.item() == 1.0 and hasattr(alpha, 'initialized') and (not alpha.initialized):
        alpha.initialize_wrapper(input, num_bits, symmetric=symmetric, init_method='default')
    alpha = torch.where(alpha > eps, alpha, eps)
    
    if symmetric:

        ttfs_spike_train = mttfs(input, alpha, Time_step)
        
        t_Imax = I_max  # = 7
        if torch.max(input) >= 7 * alpha:
            k = k_scaling
        else:
            k = 0
        
        time_idx = torch.arange(Time_step, device=input.device)
        time_mask = ((time_idx >= t_Imax - k) & (time_idx <= t_Imax + k)).float()
        ttfs_spike_train = ttfs_spike_train * (1.0 - time_mask)
        
        all_zero_mask = (ttfs_spike_train.sum(dim=-1) == 0)
        spike_time_recovered = ttfs_spike_train.argmax(dim=-1)
        spike_time_recovered = torch.where(all_zero_mask, t_Imax, spike_time_recovered)
        ttfs_spike_train = torch.zeros_like(ttfs_spike_train)
        ttfs_spike_train.scatter_(-1, spike_time_recovered.unsqueeze(-1), 1.0)
        
    else:

        ttfs_spike_train = mttfs_a(input, alpha, Time_step)
        
        t_Imax = 15  
        if torch.max(input) >= 15 * alpha:
            k = k_scaling
        else:
            k = 0
        
        time_idx = torch.arange(Time_step, device=input.device)
        time_mask = (time_idx >= t_Imax - k).float()
        ttfs_spike_train = ttfs_spike_train * (1.0 - time_mask)
        
        all_zero_mask = (ttfs_spike_train.sum(dim=-1) == 0)
        spike_time_recovered = ttfs_spike_train.argmax(dim=-1)
        spike_time_recovered = torch.where(all_zero_mask, t_Imax, spike_time_recovered)
        ttfs_spike_train = torch.zeros_like(ttfs_spike_train)
        ttfs_spike_train.scatter_(-1, spike_time_recovered.unsqueeze(-1), 1.0)
    return ttfs_spike_train, alpha.clone(), symmetric


def spike_train_matmul(spike_train, other_tensor, alpha, symmetric=True, transpose_other=True):

    T = spike_train.shape[-1]
    device = spike_train.device
    
    if transpose_other:
        # Q @ K^T: [B,H,L,D] @ [B,H,D,L] -> [B,H,L,L]
        other_for_matmul = other_tensor.transpose(-1, -2)
        result_last_dim = other_tensor.shape[2]  # L
    else:
        # attn @ V: [B,H,L,L] @ [B,H,L,D] -> [B,H,L,D]
        other_for_matmul = other_tensor
        result_last_dim = other_tensor.shape[3]  # D
    
    result = torch.zeros(spike_train.shape[0], spike_train.shape[1], 
                         spike_train.shape[2], result_last_dim, 
                         device=device, dtype=spike_train.dtype)
    
    for t in range(T):
        if symmetric:
            time_weight = T / 2 - t - 1  
        else:
            time_weight = T - t - 1     
        
        spike_t = spike_train[..., t]
        
        matmul_result = torch.matmul(spike_t, other_for_matmul)
        
        result = result + time_weight * matmul_result
    
    result = result * alpha
    
    return result


def weight_quant_fn(weight,  clip_val,  num_bits,  symmetric, quant_method, layerwise):
    if num_bits == 32:
        return weight
    elif quant_method == "bwn" and num_bits == 1:
        quant_fn = BwnQuantizer
    else:
        raise ValueError("Unknown quant_method")

    weight = quant_fn.apply(weight, clip_val,  num_bits, layerwise)
    return weight


class QuantizeLinear(nn.Linear):

    def __init__(self, *kargs, clip_val=2.5, weight_bits=8, input_bits=8, learnable=False, symmetric=True,
                 weight_layerwise=True, input_layerwise=True, weight_quant_method="twn", input_quant_method="uniform",
                 **kwargs):
        super(QuantizeLinear, self).__init__(*kargs, **kwargs)
        self.weight_bits = weight_bits
        self.input_bits = input_bits
        self.learnable = learnable
        self.symmetric = symmetric
        self.weight_layerwise = weight_layerwise
        self.input_layerwise = input_layerwise
        self.weight_quant_method = weight_quant_method
        self.input_quant_method = input_quant_method
        self._build_weight_clip_val(weight_quant_method, learnable, init_val=clip_val)
        self._build_input_clip_val(input_quant_method, learnable, init_val=clip_val)
        self.move = LearnableBias(self.weight.shape[1])

    def _build_weight_clip_val(self, quant_method, learnable, init_val):
        if quant_method == 'uniform':
            # init_val = self.weight.mean().item() + 3 * self.weight.std().item()
            self.register_buffer('weight_clip_val', torch.tensor([-init_val, init_val]))
            if learnable:
                self.weight_clip_val = nn.Parameter(self.weight_clip_val)
        elif quant_method == 'elastic':
            assert learnable, 'Elastic method must use leranable step size!'
            self.weight_clip_val = AlphaInit(torch.tensor(1.0)) # stepsize will be initialized in the first quantization
        else:
            self.register_buffer('weight_clip_val', None)

    def _build_input_clip_val(self, quant_method, learnable, init_val):
        if quant_method == 'uniform':
            self.register_buffer('input_clip_val', torch.tensor([-init_val, init_val]))
            if learnable:
                self.input_clip_val = nn.Parameter(self.input_clip_val)
        elif quant_method == 'elastic' or quant_method == 'bwn':
            assert learnable, 'Elastic method must use leranable step size!'
            self.input_clip_val = AlphaInit(torch.tensor(1.0))  # stepsize will be initialized in the first quantization
        else:
            self.register_buffer('input_clip_val', None)

    def forward(self, input):
        # quantize weight
        weight = weight_quant_fn(self.weight, self.weight_clip_val, num_bits=self.weight_bits, symmetric=self.symmetric,
                                 quant_method=self.weight_quant_method, layerwise=self.weight_layerwise)
        # quantize input
        input = self.move(input)
        input = act_quant_fn(input, self.input_clip_val, num_bits=self.input_bits, symmetric=self.symmetric,
                             quant_method=self.input_quant_method, layerwise=self.input_layerwise)
        #print("weight",weight.shape)
        out = nn.functional.linear(input, weight)
        #print("out",out.shape)
        if not self.bias is None:
            out += self.bias.view(1, -1).expand_as(out)

        return out


class QuantizeEmbedding(nn.Embedding):

    def __init__(self, *kargs, clip_val=2.5, weight_bits=8, learnable=False, symmetric=True,
                 embed_layerwise=False, weight_quant_method="twn", **kwargs):
        super(QuantizeEmbedding, self).__init__(*kargs, **kwargs)
        self.weight_bits = weight_bits
        self.learnable = learnable
        self.symmetric = symmetric
        self.embed_layerwise = embed_layerwise
        self.weight_quant_method = weight_quant_method
        self._build_embed_clip_val(weight_quant_method, learnable, init_val=clip_val)

    def _build_embed_clip_val(self, quant_method, learnable, init_val):
        if quant_method == 'uniform':
            self.register_buffer('embed_clip_val', torch.tensor([-init_val, init_val]))
            if learnable:
                self.embed_clip_val = nn.Parameter(self.embed_clip_val)
        elif quant_method == 'elastic':
            assert learnable, 'Elastic method must use leranable step size!'
            self.embed_clip_val = AlphaInit(torch.tensor(1.0)) # stepsize will be initialized in the first quantization
        else:
            self.register_buffer('embed_clip_val', None)

    def forward(self, input):
        weight = weight_quant_fn(self.weight, self.embed_clip_val, num_bits=self.weight_bits, symmetric=self.symmetric,
                                 quant_method=self.weight_quant_method, layerwise=self.embed_layerwise)

        out = nn.functional.embedding(
            input, weight, self.padding_idx, self.max_norm,
            self.norm_type, self.scale_grad_by_freq, self.sparse)

        return out

