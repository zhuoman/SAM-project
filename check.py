"""One real validation pair, frozen SAM, random ResNet and prompt weights. No optimizer."""
import sys
import tempfile
from types import SimpleNamespace
from run import (Path, torch, np, normalize, to_tensor, episodes, frames, Network,
                 SamAutomaticMaskGenerator, SamPredictor, sam_model_registry, decode, objective, export)
from network import exclusive

torch.set_num_threads(4)
torch.manual_seed(321)
args = SimpleNamespace(dataset='pascal',fold=1,shot=1,action='plot',original_pairs=True,
                       splits=Path(sys.argv[2]))
pairs = list(episodes(args))
c,names = pairs[0]
images,labels = zip(*(frames(Path(sys.argv[1]),'pascal',n,c) for n in names))
x = normalize(torch.stack([to_tensor(im) for im in images]),[.485,.456,.406],[.229,.224,.225]).cuda()
mask = labels[1][None].cuda()==1
sam = sam_model_registry['vit_h'](checkpoint=sys.argv[3]).cuda().eval().requires_grad_(False)
gen = SamAutomaticMaskGenerator(sam,points_per_batch=16)
regions = [torch.as_tensor(np.stack([r['segmentation'] for r in gen.generate(im)]),device='cuda')
           for im in images]
print(names, [len(r) for r in regions])
for r in regions:
    assert torch.equal(exclusive(r).sum(0),r.any(0).float())
pred = SamPredictor(sam)
pred.set_image(images[0])
for mode in ['Base','Only1','Only2','Full']:
    net = Network(mode,False).cuda()
    tokens, aux = net(x,mask,regions)
    logits = decode(sam,pred.get_image_embedding(),tokens)
    loss = objective(logits,labels[0].cuda(),aux)
    assert torch.isfinite(loss)
    loss.backward()
    assert net.project[0].weight.grad.norm()>0
    if net.ose is not None:
        assert net.ose.value.weight.grad.norm()>0
    if net.ocp:
        assert aux['prior'].min()>=0 and aux['orth'].isfinite()
        assert net.prompt.match.in_proj_weight.grad.norm()>0
    with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
        export(Path(tmp),images,labels,logits.detach(),aux)
        print(mode,tuple(logits.shape),len(list(Path(tmp).glob('*.png'))))
