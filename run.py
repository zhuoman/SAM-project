"""Train, evaluate or plot one mode. Use --help for input paths.
Splits point to data/splits/lists. The dataset root contains VOC2012 or MSCOCO14.
"""
import argparse
import ast
import random
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import normalize, to_tensor
from network import Network, objective
from segment_anything import sam_model_registry, SamPredictor, SamAutomaticMaskGenerator
from draw.export_required_figures import export


def frames(root, dataset, name, category):
    if dataset == 'pascal':
        folder = root/'VOC2012'
        images, labels = folder/'JPEGImages', folder/'SegmentationClassAug'
    else:
        folder = root/'MSCOCO14'
        part = 'val2014' if 'val2014' in name else 'train2014'
        images, labels = folder/part, folder/'annotations'/part
    rgb = Image.open(images/(name+'.jpg')).convert('RGB').resize((512,512), Image.Resampling.BILINEAR)
    label = np.array(Image.open(labels/(name+'.png')).resize((512,512), Image.Resampling.NEAREST))
    return np.array(rgb), torch.from_numpy(np.where(label==255,255,label==category).astype('int64'))


def episodes(args):
    split = 'train' if args.action == 'train' else 'val'
    path = args.splits/args.dataset/'fss_list'/split/f'sub_class_file_list_{args.fold}.txt'
    entries = ast.literal_eval(path.read_text())
    groups = {int(k):sorted({Path(pair[0]).stem for pair in rows}) for k,rows in entries.items()}
    if args.original_pairs:
        if (args.dataset,args.fold,args.shot,args.action) != ('pascal',1,1,'plot'):
            raise ValueError('Original pairs require plot --dataset pascal --fold 1 --shot 1')
        for c,q,s in [(6,'2011_000312','2007_003137'),(8,'2007_009221','2010_004104'),
                      (10,'2007_008973','2011_000548')]:
            assert q in groups[c] and s in groups[c]
            yield c,[q,s]
        return
    rng = random.Random(args.seed)
    for _ in range(args.episodes):
        c = rng.choice(sorted(groups))
        yield c, rng.sample(groups[c], args.shot+1)


def decode(sam, embedding, tokens):
    _, dense = sam.prompt_encoder(points=None, boxes=None, masks=None)
    logits,_ = sam.mask_decoder(image_embeddings=embedding,
        image_pe=sam.prompt_encoder.get_dense_pe(), sparse_prompt_embeddings=tokens,
        dense_prompt_embeddings=dense, multimask_output=False)
    return sam.postprocess_masks(logits,(sam.image_encoder.img_size,)*2,(512,512))[0,0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['train','eval','plot'])
    p.add_argument('--mode',choices=['Base','Only1','Only2','Full'],default='Full')
    p.add_argument('--dataset',choices=['pascal','coco'],default='pascal')
    p.add_argument('--fold',type=int,choices=range(4),default=1)
    p.add_argument('--shot',type=int,choices=[1,5],default=1)
    for key in ['data','splits','backbone','sam']:
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--out',type=Path,default=Path('runs'))
    p.add_argument('--episodes',type=int,default=1000,help='Total sampled episodes')
    p.add_argument('--seed',type=int,default=321)
    p.add_argument('--device',default='cuda')
    p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--orth',type=float,default=.05)
    p.add_argument('--seg',type=float,default=1.)
    p.add_argument('--tokens',type=int,default=50)
    p.add_argument('--original-pairs',action='store_true')
    a = p.parse_args()
    training = a.action=='train'
    if not training and not a.checkpoint:
        p.error('Provide a matching paper checkpoint')
    torch.manual_seed(a.seed)
    net = Network(a.mode,str(a.backbone),a.tokens).to(a.device).train(training)
    meta = (a.mode,a.dataset,a.fold,a.tokens)
    if a.checkpoint:
        state = torch.load(a.checkpoint,map_location='cpu',weights_only=True)
        if state['meta'] != meta:
            raise ValueError('Mode, dataset, fold or token count mismatch')
        net.load_state_dict(state['model'])
    sam = sam_model_registry['vit_h'](checkpoint=str(a.sam)).to(a.device).eval().requires_grad_(False)
    predictor = SamPredictor(sam)
    generator = SamAutomaticMaskGenerator(sam) if net.ose is not None else None
    out = a.out/a.dataset/f'fold{a.fold}'/a.mode/f'{a.shot}shot'
    out.mkdir(parents=True,exist_ok=True)
    opt = torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=1e-6) if training else None
    totals = {}
    for step,(category,names) in enumerate(episodes(a),1):
        images, labels = zip(*(frames(a.data,a.dataset,name,category) for name in names))
        batch = normalize(torch.stack([to_tensor(im) for im in images]),
                          [.485,.456,.406],[.229,.224,.225]).to(a.device)
        regions = []
        if generator:
            for im in images:
                masks = [r['segmentation'] for r in generator.generate(im)]
                regions.append(torch.as_tensor(np.stack(masks) if masks else np.zeros((0,512,512)),
                                               device=a.device,dtype=torch.bool))
        predictor.set_image(images[0])
        target = labels[0].to(a.device)
        with torch.set_grad_enabled(training):
            tokens,aux = net(batch,torch.stack(labels[1:]).to(a.device)==1,regions)
            logits = decode(sam,predictor.get_image_embedding(),tokens)
            if training:
                loss = objective(logits,target,aux,a.seg,a.orth)
                opt.zero_grad()
                loss.backward()
                opt.step()
                if step%20==0:
                    print(step,float(loss.detach()))
                continue
        if a.action=='plot':
            export(out/f'{step:04d}_{names[0]}',images,labels,logits,aux)
        valid = target!=255
        pred, gt = logits[valid]>=0, target[valid]==1
        totals.setdefault(category,np.zeros((2,2),dtype=np.int64))
        totals[category] += np.array([[int((x&y).sum()),int((x|y).sum())]
                                     for x,y in [(~pred,~gt),(pred,gt)]])
    if training:
        torch.save(dict(meta=meta,model=net.state_dict()),out/'last.pt')
    else:
        counts = np.stack(list(totals.values()))
        combined = counts.sum(0)
        print('classes',sorted(totals),'mIoU',100*np.mean(counts[:,1,0]/counts[:,1,1].clip(1)),
              'FB-IoU',100*np.mean(combined[:,0]/combined[:,1].clip(1)))


if __name__ == '__main__':
    main()
