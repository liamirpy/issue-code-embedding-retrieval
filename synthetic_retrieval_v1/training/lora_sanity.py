"""One temporary synthetic-only AdamW step, then exact trainable-state restoration."""
from pathlib import Path
import tempfile
import torch
from .dataset import sha256
from .lora_model import base_fingerprint,trainable_state,restore_trainables
from .lora_checkpoint import save_lora_checkpoint,load_lora_checkpoint


def optimizer_for(model):
    adapters=model.adapter_parameters();head=list(model.projection.parameters())
    wanted={id(p) for p in model.trainable_parameters()}
    combined=[*adapters,*head]
    if len(combined)!=len({id(p) for p in combined}) or {id(p) for p in combined}!=wanted:
        raise ValueError('Optimizer inventory does not exactly match adapters plus projection')
    return torch.optim.AdamW([{'params':adapters,'lr':.0002},{'params':head,'lr':.001}],weight_decay=.0001)


def gradient_audit(model):
    groups={'lora_A':[],'lora_B':[],'projection':[]};missing=[]
    for name,p in model.named_parameters():
        if not p.requires_grad:
            if p.grad is not None:raise ValueError('Frozen base has gradients: '+name)
            continue
        group='projection' if name.startswith('projection.') else 'lora_A' if '.lora_A.' in name else 'lora_B'
        if p.grad is None:missing.append(name);continue
        if not torch.isfinite(p.grad).all():raise ValueError('Nonfinite trainable gradient: '+name)
        groups[group].append(p.grad.detach().double().square().sum())
    if missing:raise ValueError('Missing trainable gradients: '+str(missing))
    return {k:float(torch.stack(v).sum().sqrt()) if v else 0. for k,v in groups.items()}


def verify_before_training(model,batch,criterion,workspace):
    state=trainable_state(model);base_before=base_fingerprint(model)
    bank_before=criterion.candidate_vectors.detach().clone()
    cpu_rng=torch.random.get_rng_state();cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    device=model.projection.weight.device
    data={key:batch[key].to(device) for key in ('input_ids','attention_mask')}
    optimizer=optimizer_for(model)
    try:
        model.eval()
        with torch.no_grad():
            with model.encoder.disable_adapter():bare=model(**data)
            initial=model(**data)
        initial_error=float((initial-bare).abs().max())
        if not torch.allclose(initial,bare,rtol=1e-5,atol=1e-6):raise ValueError('Zero-initialized LoRA changes baseline outputs')
        model.train();loss=criterion(model(**data),batch['target_indices']);loss.backward()
        first=gradient_audit(model)
        if first['lora_B']<=0 or first['projection']<=0:raise ValueError('Expected B/projection gradients absent')
        # A normally has zero gradient on step one because B initializes to zero.
        norm=torch.nn.utils.clip_grad_norm_(list(model.trainable_parameters()),1.,error_if_nonfinite=True)
        optimizer.step();optimizer.zero_grad(set_to_none=True)
        if base_fingerprint(model)!=base_before:raise ValueError('Base Qwen weights changed in sanity step')
        loss2=criterion(model(**data),batch['target_indices']);loss2.backward();second=gradient_audit(model)
        if min(second.values())<=0:raise ValueError('Expected post-step A/B/projection gradients absent')
        optimizer.zero_grad(set_to_none=True)
        if criterion.candidate_vectors.grad is not None or not torch.equal(bank_before,criterion.candidate_vectors):
            raise ValueError('Code vectors changed or received gradients')
        trained=trainable_state(model)
        if not any(not torch.equal(state[n],v) for n,v in trained.items() if '.lora_' in n):raise ValueError('Adapters did not update')
        if not any(not torch.equal(state[n],v) for n,v in trained.items() if n.startswith('projection.')):raise ValueError('Projection did not update')
        with torch.no_grad():saved_outputs=model(**data).detach().clone()
        with tempfile.TemporaryDirectory(prefix='lora-sanity-',dir=workspace) as temp:
            path=Path(temp)/'checkpoint';save_lora_checkpoint(path,model,{'stage':'temporary_sanity'})
            with torch.no_grad():
                for p in model.trainable_parameters():p.add_(.125)
            load_lora_checkpoint(path,model)
            if not all(torch.equal(v,trainable_state(model)[n]) for n,v in trained.items()):raise ValueError('Checkpoint trainable restore differs')
            with torch.no_grad():restored_outputs=model(**data)
            if not torch.equal(saved_outputs,restored_outputs):raise ValueError('Checkpoint forward restoration differs')
        record={'status':'passed','temporary_optimizer_steps':1,'gradient_only_forwards_after_step':1,
            'first_gradients':first,'post_step_gradients':second,'first_A_zero_expected_from_B_zero':first['lora_A']==0,
            'combined_gradient_norm_before_clip':float(norm),'initial_adapter_vs_disabled_output_max_error':initial_error,
            'frozen_base_sha256':base_before,'base_unchanged_after_step':True,'code_vectors_unchanged':True,
            'adapter_and_projection_checkpoint_exact_restore':True,'sanity_data':'first original synthetic minibatch only; no real issues'}
    finally:
        restore_trainables(model,state);model.zero_grad(set_to_none=True)
        torch.random.set_rng_state(cpu_rng)
        if cuda_rng is not None:torch.cuda.set_rng_state_all(cuda_rng)
    if not all(torch.equal(v,trainable_state(model)[n]) for n,v in state.items()):raise ValueError('Sanity did not restore original trainable state')
    record['exact_initial_state_restored_before_full_training']=True
    return record
