"""Original InfoNCE plus a margin-free hardest-eligible-negative logistic term."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .loss import RepositoryInfoNCELoss, _normalize

RANKING_TEMPERATURE=0.01
RANKING_WEIGHT=1.0
# Prespecified broad detectability/scale gates, not a search or performance rule.
MIN_GRADIENT_NORM=1e-12
MIN_GRADIENT_RATIO=1e-4
MAX_GRADIENT_RATIO=1e4


class HardNegativeInfoNCE(nn.Module):
    def __init__(self,candidate_vectors,targets):
        super().__init__()
        self.infonce=RepositoryInfoNCELoss(candidate_vectors,targets,temperature=.07)
        self.ranking_temperature=RANKING_TEMPERATURE
        self.ranking_weight=RANKING_WEIGHT
        self.register_buffer('lexical_order',torch.tensor(sorted(range(len(targets)),key=lambda i:(targets[i].function_id,targets[i].inventory_entry_id)),dtype=torch.int64,device=candidate_vectors.device))

    def components(self,queries,target_indices):
        indices=self.infonce._indices(queries,target_indices)
        # Preserve the existing loss call exactly; no alternative CE code path.
        info=self.infonce(queries,indices)
        with torch.autocast(device_type=queries.device.type,enabled=False):
            normalized=_normalize(queries,'Query vectors',min_norm=1e-12)
            bank=self.infonce.candidate_vectors
            scores=normalized@bank.T
            allowed=self.infonce.candidate_mask[indices].clone()
            allowed.scatter_(1,indices[:,None],False)
            if not bool(allowed.any(dim=1).all()):raise ValueError('No eligible hard negative')
            ordered=scores[:,self.lexical_order].masked_fill(~allowed[:,self.lexical_order],-torch.inf)
            negatives=self.lexical_order[ordered.argmax(dim=1)]
            positive_score=scores.gather(1,indices[:,None]).squeeze(1)
            negative_score=scores.gather(1,negatives[:,None]).squeeze(1)
            gaps=positive_score-negative_score
            ranking=F.softplus(-gaps/self.ranking_temperature).mean()
            total=info+self.ranking_weight*ranking
        if not bool(torch.isfinite(total)):raise ValueError('Nonfinite hybrid loss')
        with torch.no_grad():
            wide=F.normalize(bank.double(),dim=1)
            code_cosines=(wide[indices]*wide[negatives]).sum(dim=1)
        return {'total':total,'infonce':info,'ranking':ranking,'positive_scores':positive_score,
                'negative_scores':negative_score,'gaps':gaps,'negative_indices':negatives,'positive_negative_code_cosines':code_cosines}

    def forward(self,queries,target_indices):return self.components(queries,target_indices)['total']


def gradient_contributions(parts,parameters):
    parameters=list(parameters)
    a=torch.autograd.grad(parts['infonce'],parameters,retain_graph=True)
    b=torch.autograd.grad(RANKING_WEIGHT*parts['ranking'],parameters,retain_graph=True)
    if not all(bool(torch.isfinite(g).all()) for g in (*a,*b)):raise ValueError('Nonfinite component gradients')
    an=float(torch.sqrt(sum(g.double().square().sum() for g in a)))
    bn=float(torch.sqrt(sum(g.double().square().sum() for g in b)))
    dot=float(sum((x.double()*y.double()).sum() for x,y in zip(a,b)))
    return {'infonce_gradient_norm':an,'weighted_ranking_gradient_norm':bn,
            'ranking_to_infonce_gradient_ratio':bn/an if an>0 else None,
            'gradient_cosine':dot/(an*bn) if an>0 and bn>0 else None}


def require_gradient_sanity(record):
    a=record['infonce_gradient_norm'];b=record['weighted_ranking_gradient_norm'];ratio=record['ranking_to_infonce_gradient_ratio']
    if (not all(math.isfinite(x) for x in (a,b)) or min(a,b)<MIN_GRADIENT_NORM or ratio is None
            or not MIN_GRADIENT_RATIO<=ratio<=MAX_GRADIENT_RATIO):
        raise ValueError('Preregistered gradient sanity gate failed; stop without tuning lambda/temperature')
