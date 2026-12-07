"""Strict q/v LoRA wrapper, retaining baseline token pooling and affine output."""
import hashlib,re
import torch
from torch import nn
from torch.nn import functional as F
from .model import ProjectionQueryEncoder,last_token_pool,_checked_mask

PEFT_VERSION='0.21.0'
LORA_CONFIG={'r':8,'lora_alpha':16,'lora_dropout':0.0,'target_modules':['q_proj','v_proj'],
             'bias':'none','init_lora_weights':True,'use_rslora':False,'use_dora':False}


def expected_attention_modules(encoder):
    layers=getattr(encoder.config,'num_hidden_layers',None)
    found={name:module for name,module in encoder.named_modules() if name.split('.')[-1] in ('q_proj','v_proj')}
    if not isinstance(layers,int) or len(found)!=2*layers:raise ValueError('Expected exactly q_proj and v_proj in every Qwen3 layer')
    for name,module in found.items():
        if not re.fullmatch(r'(?:.*\.)?layers\.\d+\.self_attn\.(q_proj|v_proj)',name) or not isinstance(module,nn.Linear):
            raise ValueError('Unexpected attention module name/type: '+name)
    if {int(re.search(r'layers\.(\d+)\.',name)[1]) for name in found}!=set(range(layers)):
        raise ValueError('Qwen3 attention layer indices differ')
    return found


class LoRAQueryEncoder(ProjectionQueryEncoder):
    def __init__(self,encoder,*,revision):
        from importlib.metadata import version
        if version('peft')!=PEFT_VERSION:raise ValueError('Use preregistered peft=='+PEFT_VERSION)
        from peft import LoraConfig,TaskType,get_peft_model
        modules=expected_attention_modules(encoder)
        self.expected_adapter_count=sum(8*(m.in_features+m.out_features) for m in modules.values())
        matched=list(modules)
        super().__init__(encoder,revision=revision)
        cfg=LoraConfig(**{**LORA_CONFIG,'target_modules':matched},task_type=TaskType.FEATURE_EXTRACTION)
        self.encoder=get_peft_model(self.encoder,cfg,autocast_adapter_dtype=True)
        self.matched_attention_modules=matched
        self.encoder.eval()
        self.parameter_audit()

    def train(self,mode=True):
        # Eval mode matches baseline backbone dropout behavior; it does not
        # disable autograd. Adapter dropout is explicitly zero.
        nn.Module.train(self,mode);self.encoder.eval();return self

    def trainable_parameters(self):
        return (p for p in self.parameters() if p.requires_grad)

    def adapter_parameters(self):
        return [p for name,p in self.named_parameters() if name.startswith('encoder.') and p.requires_grad]

    def parameter_audit(self):
        adapters=[];base=[];head=[]
        for name,p in self.named_parameters():
            is_adapter=bool(re.fullmatch(r'encoder\..*\.self_attn\.(?:q_proj|v_proj)\.lora_[AB]\.default\.weight',name))
            if name.startswith('projection.'):
                if not p.requires_grad or p.dtype!=torch.float32:raise ValueError('Projection must be trainable float32')
                head.append((name,p))
            elif is_adapter:
                if not p.requires_grad or p.dtype!=torch.float32:raise ValueError('Adapters must be trainable float32')
                adapters.append((name,p))
            else:
                if p.requires_grad:raise ValueError('Unintended trainable base parameter: '+name)
                base.append((name,p))
        if sum(p.numel() for _,p in adapters)!=self.expected_adapter_count or len(adapters)!=2*len(self.matched_attention_modules):
            raise ValueError('Attached LoRA parameter inventory differs from q/v shapes')
        if sum(p.numel() for _,p in head)!=262400:raise ValueError('Affine projection changed')
        return {'adapter_parameters':sum(p.numel() for _,p in adapters),'projection_parameters':262400,
                'total_trainable_parameters':sum(p.numel() for _,p in adapters)+262400,
                'frozen_base_parameters':sum(p.numel() for _,p in base),
                'matched_attention_modules':self.matched_attention_modules,
                'trainable_names':[n for n,_ in adapters+head],
                'base_dtypes':sorted({str(p.dtype) for _,p in base})}

    def forward(self,input_ids,attention_mask):
        if input_ids.ndim!=2 or input_ids.dtype not in (torch.int32,torch.int64):raise ValueError('Invalid token IDs')
        _checked_mask(attention_mask,tuple(input_ids.shape),input_ids.device)
        self.encoder.eval()
        # Deliberately no no_grad(): adapters need gradients through Qwen.
        output=self.encoder(input_ids=input_ids,attention_mask=attention_mask,use_cache=False,return_dict=True)
        pooled=last_token_pool(output.last_hidden_state,attention_mask)
        features=pooled.to(device=self.projection.weight.device,dtype=torch.float32)
        with torch.autocast(device_type=features.device.type,enabled=False):
            projected=self.projection(features).float()
            norm=projected.norm(dim=-1)
            if not torch.isfinite(projected).all() or not (norm>=1e-12).all():raise ValueError('Invalid projected query')
            return F.normalize(projected,dim=-1)


def trainable_state(model):
    return {name:p.detach().cpu().clone().contiguous() for name,p in model.named_parameters() if p.requires_grad}

def restore_trainables(model,state):
    current={n:p for n,p in model.named_parameters() if p.requires_grad}
    if set(state)!=set(current):raise ValueError('Adapter/projection state keys differ')
    for name,p in current.items():
        v=state[name]
        if v.shape!=p.shape or v.dtype!=p.dtype or not torch.isfinite(v).all():raise ValueError('Invalid trainable tensor: '+name)
    with torch.no_grad():
        for name,p in current.items():p.copy_(state[name].to(p.device))

def base_fingerprint(model):
    digest=hashlib.sha256()
    for name,p in model.named_parameters():
        if not p.requires_grad:
            digest.update(name.encode());digest.update(str(p.dtype).encode())
            digest.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()
