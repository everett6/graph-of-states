"""Controlled adapters and resumable state."""
import os, random
from pathlib import Path
import numpy as np
import torch


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32=False


def trainable_count(model): return sum(p.numel() for p in model.parameters() if p.requires_grad)


def configure(base, variant, lora_rank=2, lora_targets='qv', recurrent=None):
    base.requires_grad_(False)
    if variant=='frozen': return base
    if variant=='recurrent':
        # Shared-weight re-passing of a middle block; LoRA only on that block (shared by all passes).
        from peft import LoraConfig,get_peft_model
        from gos_recurrent import attach_recurrence,block_lora_targets,recurrence_parameters
        spec=recurrent or {}
        start,end=spec.get('start',18),spec.get('end',24)
        attach_recurrence(base,start,end,spec.get('max_passes',4),spec.get('rank',64))
        base.requires_grad_(False)
        model=get_peft_model(base,LoraConfig(r=spec.get('lora_rank',16),lora_alpha=2*spec.get('lora_rank',16),
            lora_dropout=0,target_modules=block_lora_targets(start,end),task_type='CAUSAL_LM'))
        for parameter in recurrence_parameters(model): parameter.requires_grad_(True)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        model.enable_input_require_grads()
        return model
    if variant=='lora':
        from peft import LoraConfig,get_peft_model
        model=get_peft_model(base,LoraConfig(r=lora_rank,lora_alpha=2*lora_rank,lora_dropout=0,
            # 'all-linear' adapts attention and MLP projections (attention-only LoRA underperforms in RL).
            target_modules={'qv':['q_proj','v_proj'],'all-linear':'all-linear'}[lora_targets],task_type='CAUSAL_LM'))
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        model.enable_input_require_grads()
        return model
    raise ValueError('Unknown variant')


def save_checkpoint(path,model,optimizer,step,metadata):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    state={'format_version':1,'step':step,'metadata':metadata,
        'parameters':{n:p.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad},
        'optimizer':optimizer.state_dict() if optimizer else None,
        'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        'python_rng':random.getstate(),'numpy_rng':np.random.get_state()}
    temporary=path.with_suffix(path.suffix+'.tmp');torch.save(state,temporary);os.replace(temporary,path)


def load_checkpoint(path,model,optimizer,metadata):
    state=torch.load(path,map_location='cpu',weights_only=False) # Only trusted local checkpoints.
    if state['format_version']!=1 or state['metadata']!=metadata: raise ValueError('Checkpoint configuration/data mismatch')
    parameters={n:p for n,p in model.named_parameters() if p.requires_grad}
    if parameters.keys()!=state['parameters'].keys() or any(parameters[n].shape!=v.shape for n,v in state['parameters'].items()):
        raise ValueError('Checkpoint parameter mismatch')
    with torch.no_grad():
        for n,v in state['parameters'].items(): parameters[n].copy_(v)
    if optimizer is not None: optimizer.load_state_dict(state['optimizer'])
    torch.set_rng_state(state['torch_rng']);random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng'])
    if state['cuda_rng']: torch.cuda.set_rng_state_all(state['cuda_rng'])
    return state['step']

