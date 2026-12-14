"""Paper equations 1–19. Base/Only1 use the VRP prompt decoder."""
import torch
from torch import nn
import torch.nn.functional as F

from resnet import resnet50
from transformer_decoder import transformer_decoder


def exclusive(masks):
    order = masks.flatten(1).sum(1).argsort(stable=True)
    rank = torch.arange(1, len(order)+1, device=masks.device)[:, None, None]
    owner = (masks[order] * rank).amax(0)
    return (owner == rank).float()


class OSE(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.value = nn.Linear(dim, dim, bias=False)

    def forward(self, feature, masks):
        if not len(masks):
            return feature
        regions = F.interpolate(exclusive(masks)[None], feature.shape[-2:], mode='nearest')[0]
        weights = regions.flatten(1)
        weights = weights[weights.sum(1) > 0]
        if not len(weights):
            return feature
        nodes = F.normalize(weights, p=1, dim=1) @ feature.flatten(1).T
        unit = F.normalize(nodes, dim=1)
        attention = (unit @ unit.T).softmax(-1)
        enhanced = attention @ self.value(nodes)
        return feature + (enhanced.T @ weights).reshape_as(feature)


def orthogonal(a):
    v = F.normalize(a, dim=-1)
    n = v.size(1)
    off = ~torch.eye(n, dtype=torch.bool, device=v.device)
    return (v @ v.transpose(1, 2))[:, off].mean() if n > 1 else a.sum()*0


class Extract(nn.Module):
    def __init__(self, n, dim):
        super().__init__()
        self.tokens = nn.Embedding(n, dim)
        self.cross = nn.MultiheadAttention(dim, 4, batch_first=True)
        self.self_attn = nn.MultiheadAttention(dim, 4, batch_first=True)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, mask=None):
        x = x.flatten(2).transpose(1, 2)
        ignore = None if mask is None else ~mask.flatten(1).bool()
        if ignore is not None and ignore.all(1).any():
            raise ValueError('Empty support foreground')
        z, a = self.cross(self.tokens.weight.expand(len(x), -1, -1), x, x,
                          key_padding_mask=ignore)
        return self.norm(z + self.self_attn(z, z, z, need_weights=False)[0]), a


class OCP(nn.Module):
    def __init__(self, n, dim):
        super().__init__()
        self.support = Extract(n, dim)
        self.query = Extract(n, dim)
        self.match = nn.MultiheadAttention(dim, 4, batch_first=True)

    def forward(self, s, q, mask):
        ps, a = self.support(s, mask)
        pq, b = self.query(q)
        tokens = self.match(ps, pq, pq, need_weights=False)[0]
        return tokens, dict(orth=orthogonal(a)+orthogonal(b),
                            support=a, query=b)


class Network(nn.Module):
    def __init__(self, mode, backbone, n=50):
        super().__init__()
        self.encoder = resnet50(pretrained=backbone).requires_grad_(False).eval()
        self.project = nn.Sequential(nn.Conv2d(1536, 256, 1, bias=False),
                                     nn.ReLU(), nn.Dropout2d(.5))
        self.ose = OSE(256) if mode in ('Only1', 'Full') else None
        self.ocp = mode in ('Only2', 'Full')
        self.merge = nn.Conv2d(513, 256, 1)
        self.prompt = OCP(n, 256) if self.ocp else transformer_decoder(None, n, 256, 512)

    def forward(self, images, support_masks, regions):
        # One episode, query first. Average the K per-support prompts.
        e = self.encoder.eval()
        with torch.no_grad():
            x = e.relu1(e.bn1(e.conv1(images)))
            x = e.relu2(e.bn2(e.conv2(x)))
            x = e.maxpool(e.relu3(e.bn3(e.conv3(x))))
            mid = e.layer2(e.layer1(x))
            deep = e.layer3(mid)
            mask = F.adaptive_max_pool2d(support_masks[:, None].float(), deep.shape[-2:])
        features = self.project(torch.cat([mid, deep], 1))
        if self.ose is not None:
            assert len(features) == len(regions)
            features = torch.stack([self.ose(x, m) for x, m in zip(features, regions)])
        s = features[1:]
        q = features[:1].expand_as(s)
        def pool(w):
            return (s*w).sum((2,3), True) / w.sum((2,3), True).clamp_min(1)
        fg = pool(mask)
        if self.ocp:
            prior = F.relu(F.cosine_similarity(q, fg) -
                           F.cosine_similarity(q, pool(1-mask)))[:, None]
        else:
            high = e.layer4(torch.cat([deep[:1], deep[1:]*mask]))
            h = F.normalize(high.flatten(2), dim=1)
            prior = ((h[1:]*mask.flatten(2)).transpose(1,2) @ h[:1]).amax(1).reshape_as(mask)
        def fuse(x, guidance):
            if self.ocp:
                return self.merge(torch.cat([x, guidance, fg.expand_as(x)], 1))
            return F.relu(self.merge(torch.cat([x, fg.expand_as(x), 10*guidance], 1)))
        if self.ocp:
            tokens, aux = self.prompt(fuse(s, mask), fuse(q, prior), mask)
            aux['prior'] = prior.mean(0)[0]
        else:
            tokens = self.prompt(fuse(q, prior), fuse(s, mask), mask)
            aux = {'orth': tokens.new_zeros(())}
        return tokens.mean(0, keepdim=True), aux


def objective(logits, target, aux, seg_weight=1., orth_weight=.05):
    valid = target != 255
    pred, gt = logits[valid], target[valid].float()
    p = pred.sigmoid()
    dice = 1 - (2*(p*gt).sum()+1)/(p.sum()+gt.sum()+1)
    return seg_weight*(F.binary_cross_entropy_with_logits(pred, gt)+dice) + orth_weight*aux['orth']
