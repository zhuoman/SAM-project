r""" Visual Prompt Encoder training (validation) code """
import os
import argparse

import torch.optim as optim
import torch.nn as nn
import torch
import torch.nn.functional as F
import torch.distributed as dist

from model.VRP_encoder import VRP_encoder
from common.logger import Logger, AverageMeter
from common.evaluation import Evaluator
from common import utils
from data.dataset import FSSDataset
from SAM2pred import SAM_pred


def uncovered_region_loss(logits, target, coverage):
    """Balanced BCE + Dice restricted to regions missed by SAM proposals."""
    uncovered = ~coverage.bool()
    target = target.bool()
    positive = uncovered & target
    negative = uncovered & ~target
    zero = logits.sum() * 0.0
    positive_loss = F.softplus(-logits[positive]).mean() if positive.any() else zero
    negative_loss = F.softplus(logits[negative]).mean() if negative.any() else zero
    balanced_bce = 0.5 * (positive_loss + negative_loss)

    probability = logits.sigmoid() * uncovered
    restricted_target = target.to(logits.dtype) * uncovered
    intersection = (probability * restricted_target).sum()
    denominator = probability.sum() + restricted_target.sum()
    dice = 1.0 - (2.0 * intersection + 1.0) / (denominator + 1.0)
    return balanced_bce + dice


def train(args, epoch, model, sam_model, dataloader, optimizer, scheduler, training):
    r""" Train VRP_encoder model """

    utils.fix_randseed(args.seed + epoch) if training else utils.fix_randseed(args.seed)
    model.module.train_mode() if training else model.module.eval()
    average_meter = AverageMeter(dataloader.dataset)
    recall_u_intersection = torch.zeros((), device='cuda')
    recall_u_target = torch.zeros((), device='cuda')
    precision_u_prediction = torch.zeros((), device='cuda')
    iou_u_union = torch.zeros((), device='cuda')
    ocp_gate_mean = None
    ocp_gate_std = None

    for idx, batch in enumerate(dataloader):
        
        batch = utils.to_cuda(batch)
        query_sam_features = None
        support_sam_features = None
        needs_sam_gate = args.prompt_module == 'ocp_sam_adaptive'
        if ((args.graph_variant in {'reliability', 'full'} and
             args.coherence_source == 'dual') or needs_sam_gate):
            query_sam_features = sam_model.get_feat_from_np(
                batch['query_img'], batch['query_name'],
                torch.zeros(1, device=batch['query_img'].device))
        if needs_sam_gate:
            support_sam_features = sam_model.get_feat_from_np(
                batch['support_imgs'].squeeze(1),
                batch['support_names'][0],
                torch.zeros(1, device=batch['query_img'].device))
        protos, _, auxiliary = model(
            args.condition, batch['query_img'],
            batch['support_imgs'].squeeze(1),
            batch['support_masks'].squeeze(1), training,
            query_region_masks=batch.get('query_sam_masks'),
            query_region_iou=batch.get('query_sam_predicted_iou'),
            query_region_stability=batch.get('query_sam_stability_score'),
            query_sam_features=query_sam_features,
            support_sam_features=support_sam_features)

        low_masks, pred_mask = sam_model(batch['query_img'], batch['query_name'], protos)
        logit_mask = low_masks
        
        pred_mask = torch.sigmoid(logit_mask) > 0.5
        pred_mask = pred_mask.float()

        loss = model.module.compute_objective(logit_mask, batch['query_mask'])
        if args.prompt_module in {
                'ocp', 'ocp_residual', 'ocp_adaptive',
                'ocp_sam_adaptive'} and args.orth_loss_weight > 0:
            loss = loss + args.orth_loss_weight * auxiliary['orthogonality_loss']
        if 'ocp_gate_mean' in auxiliary:
            ocp_gate_mean = auxiliary['ocp_gate_mean'].detach()
            ocp_gate_std = auxiliary.get('ocp_gate_std')
            if ocp_gate_std is not None:
                ocp_gate_std = ocp_gate_std.detach()
        coverage = None
        if 'query_sam_coverage' in batch:
            coverage = F.interpolate(
                batch['query_sam_coverage'].unsqueeze(1).float(),
                size=batch['query_mask'].shape[-2:], mode='nearest').squeeze(1).bool()
            if args.uncovered_loss_weight > 0:
                loss = loss + args.uncovered_loss_weight * uncovered_region_loss(
                    logit_mask.squeeze(1), batch['query_mask'], coverage)
        if training:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

        area_inter, area_union = Evaluator.classify_prediction(pred_mask.squeeze(1), batch)
        average_meter.update(area_inter, area_union, batch['class_id'], loss.detach().clone())
        average_meter.write_process(idx, len(dataloader), epoch, write_batch_idx=50)
        if coverage is not None:
            uncovered_target = batch['query_mask'].bool() & ~coverage
            uncovered_prediction = pred_mask.squeeze(1).bool() & ~coverage
            intersection_u = uncovered_prediction & uncovered_target
            recall_u_intersection += intersection_u.sum()
            recall_u_target += uncovered_target.sum()
            precision_u_prediction += uncovered_prediction.sum()
            iou_u_union += (uncovered_prediction | uncovered_target).sum()
        if args.max_steps and idx + 1 >= args.max_steps:
            break

    average_meter.write_result('Training' if training else 'Validation', epoch)
    avg_loss = utils.mean(average_meter.loss_buf)
    miou, fb_iou = average_meter.compute_iou()
    if dist.is_initialized():
        dist.all_reduce(recall_u_intersection)
        dist.all_reduce(recall_u_target)
        dist.all_reduce(precision_u_prediction)
        dist.all_reduce(iou_u_union)
    if recall_u_target.item() > 0:
        recall_u = (recall_u_intersection / recall_u_target).item()
        precision_u = (recall_u_intersection /
                       precision_u_prediction.clamp_min(1)).item()
        iou_u = (recall_u_intersection / iou_u_union.clamp_min(1)).item()
        Logger.info(
            '*** Uncovered [@Epoch %02d] Precision_U: %.4f  Recall_U: %.4f  IoU_U: %.4f ***'
            % (epoch, precision_u, recall_u, iou_u))
    if ocp_gate_mean is not None:
        Logger.info(
            '*** OCP Gate [@Epoch %02d] Mean: %.6f  Std: %.6f ***'
            % (epoch, ocp_gate_mean.item(),
               ocp_gate_std.item() if ocp_gate_std is not None else 0.0))

    return avg_loss, miou, fb_iou


def evaluate_nshot(args, model, sam_model, dataloader):
    """Evaluate a trained checkpoint with the standard 1/5-shot protocol."""
    utils.fix_randseed(args.seed)
    model.module.eval()
    average_meter = AverageMeter(dataloader.dataset)
    recall_u_intersection = torch.zeros((), device='cuda')
    recall_u_target = torch.zeros((), device='cuda')
    precision_u_prediction = torch.zeros((), device='cuda')
    iou_u_union = torch.zeros((), device='cuda')

    for idx, batch in enumerate(dataloader):
        batch = utils.to_cuda(batch)
        pred_mask, _, logit_mask = model.module.predict_mask_nshot(
            args, batch, sam_model, nshot=args.nshot)
        loss = model.module.compute_objective(logit_mask, batch['query_mask'])
        area_inter, area_union = Evaluator.classify_prediction(pred_mask, batch)
        average_meter.update(
            area_inter, area_union, batch['class_id'], loss.detach().clone())
        average_meter.write_process(
            idx, len(dataloader), -1, write_batch_idx=50)

        coverage = batch.get('query_sam_coverage')
        if coverage is not None:
            coverage = F.interpolate(
                coverage.unsqueeze(1).float(),
                size=batch['query_mask'].shape[-2:],
                mode='nearest').squeeze(1).bool()
            uncovered_target = batch['query_mask'].bool() & ~coverage
            uncovered_prediction = pred_mask.bool() & ~coverage
            intersection_u = uncovered_prediction & uncovered_target
            recall_u_intersection += intersection_u.sum()
            recall_u_target += uncovered_target.sum()
            precision_u_prediction += uncovered_prediction.sum()
            iou_u_union += (uncovered_prediction | uncovered_target).sum()

        if args.max_steps and idx + 1 >= args.max_steps:
            break

    average_meter.write_result(
        'Validation (%d-shot)' % args.nshot, -1)
    miou, fb_iou = average_meter.compute_iou()
    if dist.is_initialized():
        dist.all_reduce(recall_u_intersection)
        dist.all_reduce(recall_u_target)
        dist.all_reduce(precision_u_prediction)
        dist.all_reduce(iou_u_union)
    if recall_u_target.item() > 0:
        recall_u = (recall_u_intersection / recall_u_target).item()
        precision_u = (recall_u_intersection /
                       precision_u_prediction.clamp_min(1)).item()
        iou_u = (recall_u_intersection / iou_u_union.clamp_min(1)).item()
        Logger.info(
            '*** Uncovered (%d-shot) Precision_U: %.4f  Recall_U: %.4f  IoU_U: %.4f ***'
            % (args.nshot, precision_u, recall_u, iou_u))
    Logger.info(
        '*** Fold %d %d-shot mIoU: %.2f  FB-IoU: %.2f ***'
        % (args.fold, args.nshot, miou.item(), fb_iou.item()))
    Logger.info('==================== Finished Evaluation ====================')
    return miou, fb_iou


if __name__ == '__main__':

    # Arguments parsing
    parser = argparse.ArgumentParser(description='Visual Prompt Encoder Pytorch Implementation')
    parser.add_argument('--datapath', type=str, required=True)
    parser.add_argument('--benchmark', type=str, default='coco', choices=['pascal', 'coco', 'fss'])
    parser.add_argument('--logpath', type=str, default='')
    parser.add_argument('--bsz', type=int, default=2) # batch size = num_gpu * bsz default num_gpu = 4
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-6)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--nworker', type=int, default=8)
    parser.add_argument('--seed', type=int, default=321)
    parser.add_argument('--fold', type=int, default=0, choices=[0, 1, 2, 3])
    parser.add_argument('--nshot', type=int, default=1, choices=[1, 5],
                        help='Number of support examples used by --eval-only')
    parser.add_argument('--condition', type=str, default='scribble', choices=['point', 'scribble', 'box', 'mask'])
    parser.add_argument('--use_ignore', type=bool, default=True, help='Boundaries are not considered during pascal training')
    parser.add_argument('--local_rank', '--local-rank', dest='local_rank', type=int, default=-1)
    parser.add_argument('--num_query', type=int, default=50)
    parser.add_argument('--prompt-module', default='vrp',
                        choices=['vrp', 'ocp', 'ocp_residual', 'ocp_adaptive',
                                 'ocp_sam_adaptive'],
                        help='Use the aligned VRP prompt encoder or object correlation prompting')
    parser.add_argument('--ocp-ablation', default='full',
                        choices=['full', 'no_support_mask', 'no_query_prior',
                                 'no_query_prototype'])
    parser.add_argument('--orth-loss-weight', type=float, default=0.05)
    parser.add_argument('--ocp-gate-init-logit', type=float, default=-3.0,
                        help='Initial residual OCP gate logit; -3 preserves the existing static default')
    parser.add_argument('--backbone', type=str, default='resnet50', choices=['vgg16', 'resnet50', 'resnet101'])
    parser.add_argument('--backbone-checkpoint', type=str, default='')
    parser.add_argument('--random-backbone', action='store_true',
                        help='Smoke tests only: initialize the backbone randomly')
    parser.add_argument('--sam-checkpoint', type=str, required=True)
    parser.add_argument('--feature-cache', type=str, default='./feats_np')
    parser.add_argument('--max-steps', type=int, default=0,
                        help='Limit batches per train/validation phase for smoke tests')
    parser.add_argument('--graph-variant', default='base',
                        choices=['base', 'original', 'reliability', 'residual', 'full'])
    parser.add_argument('--sam-region-root', type=str, default='')
    parser.add_argument('--num-sam-regions', type=int, default=80)
    parser.add_argument('--gat-layers', type=int, default=2, choices=[1, 2, 3])
    parser.add_argument('--gat-heads', type=int, default=4)
    parser.add_argument('--residual-block-size', type=int, default=8)
    parser.add_argument('--topology-similarity', type=float, default=0.25)
    parser.add_argument('--graph-alpha', type=float, default=0.1)
    parser.add_argument('--coherence-source', default='resnet',
                        choices=['resnet', 'dual'],
                        help='Use ResNet alone or SAM+ResNet for mask coherence')
    parser.add_argument('--graph-refinement', default='selective',
                        choices=['legacy', 'calibrated', 'selective'])
    parser.add_argument('--graph-topk', type=int, default=8)
    parser.add_argument('--reliability-strength', type=float, default=2.0)
    parser.add_argument('--residual-topk', type=int, default=4)
    parser.add_argument('--spatial-weight', type=float, default=0.5)
    parser.add_argument('--uncovered-loss-weight', type=float, default=0.0)
    parser.add_argument('--load-checkpoint', type=str, default='')
    parser.add_argument('--eval-only', action='store_true')
    parser.add_argument('--sam-perturbation', default='none',
                        choices=['none', 'delete', 'erode', 'noise'])
    parser.add_argument('--perturbation-severity', type=int, default=0,
                        choices=[0, 10, 30, 50])
    parser.add_argument('--perturbation-seed', type=int, default=0)
    args = parser.parse_args()
    if args.graph_variant != 'base' and not args.sam_region_root:
        parser.error('graph variants require --sam-region-root')
    if not args.eval_only and args.nshot != 1:
        parser.error('--nshot 5 is an evaluation-only setting')

    # Queue jobs are intentionally idempotent: a completed fold must not be
    # trained again when it was also launched early on another GPU.
    completion_log = os.path.join('logs', args.logpath + '.log', 'log.txt')
    if args.logpath and os.path.isfile(completion_log):
        with open(completion_log, 'r', encoding='utf-8') as log_file:
            if 'Finished Training' in log_file.read():
                print(f'Skipping completed run: {args.logpath}')
                raise SystemExit(0)

    # Distributed setting
    local_rank = int(os.environ.get('LOCAL_RANK', args.local_rank))
    args.local_rank = local_rank
    dist.init_process_group(backend='nccl')
    print('local_rank: ', local_rank)
    torch.cuda.set_device(local_rank)
    device = torch.device('cuda', local_rank)
    
    if utils.is_main_process():
        Logger.initialize(args, training=True)
    utils.fix_randseed(args.seed)
    # Model initialization
    model = VRP_encoder(args, args.backbone, False)
    if utils.is_main_process():
        Logger.log_params(model)

    sam_model = SAM_pred(args.sam_checkpoint, args.feature_cache, args.benchmark)
    sam_model.to(device)
    model.to(device)
    model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    # Device setup
    model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.local_rank], output_device=args.local_rank, find_unused_parameters=True)
    if args.load_checkpoint:
        checkpoint = torch.load(args.load_checkpoint, map_location=device)
        state_dict = checkpoint.get('state_dict', checkpoint) \
            if isinstance(checkpoint, dict) else checkpoint
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if utils.is_main_process():
            Logger.info('Loaded checkpoint: %s' % args.load_checkpoint)
            Logger.info('Missing keys: %s; unexpected keys: %s' %
                        (list(missing), list(unexpected)))
    
    for param in model.module.layer0.parameters():
        param.requires_grad = False
    for param in model.module.layer1.parameters():
        param.requires_grad = False
    for param in model.module.layer2.parameters():
        param.requires_grad = False
    for param in model.module.layer3.parameters():
        param.requires_grad = False
    for param in model.module.layer4.parameters():
        param.requires_grad = False

    optimizer = optim.AdamW([
        {'params': model.module.transformer_decoder.parameters()},
        {'params': model.module.downsample_query.parameters(), "lr": args.lr},
        {'params': model.module.merge_1.parameters(), "lr": args.lr},
        *([{'params': model.module.reliable_graph.parameters(), "lr": args.lr}]
          if args.graph_variant != 'base' else []),
        ],lr = args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.999))
    Evaluator.initialize(args)

    # Dataset initialization
    FSSDataset.initialize(
        img_size=512, datapath=args.datapath, use_original_imgsize=False,
        sam_region_root=args.sam_region_root,
        num_sam_regions=args.num_sam_regions,
        sam_perturbation=args.sam_perturbation,
        perturbation_severity=args.perturbation_severity,
        perturbation_seed=args.perturbation_seed)
    dataloader_trn = FSSDataset.build_dataloader(args.benchmark, args.bsz, args.nworker, args.fold, 'trn')

    dataloader_val = FSSDataset.build_dataloader(
        args.benchmark, args.bsz, args.nworker, args.fold, 'val',
        shot=args.nshot if args.eval_only else 1)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max= args.epochs * len(dataloader_trn))
    if args.eval_only:
        with torch.no_grad():
            evaluate_nshot(args, model, sam_model, dataloader_val)
        if utils.is_main_process():
            Logger.tbd_writer.close()
        dist.destroy_process_group()
        raise SystemExit(0)
    # Training 
    best_val_miou = float('-inf')
    best_val_loss = float('inf')
    for epoch in range(args.epochs):

        trn_loss, trn_miou, trn_fb_iou = train(args, epoch, model, sam_model, dataloader_trn, optimizer, scheduler, training=True)
        with torch.no_grad():
            val_loss, val_miou, val_fb_iou = train(args, epoch, model, sam_model, dataloader_val, optimizer, scheduler, training=False)

        # Save the best model
        if val_miou > best_val_miou:
            best_val_miou = val_miou
            if utils.is_main_process():
                Logger.save_model_miou(model, epoch, val_miou)
        if utils.is_main_process():
            Logger.tbd_writer.add_scalars('data/loss', {'trn_loss': trn_loss, 'val_loss': val_loss}, epoch)
            Logger.tbd_writer.add_scalars('data/miou', {'trn_miou': trn_miou, 'val_miou': val_miou}, epoch)
            Logger.tbd_writer.add_scalars('data/fb_iou', {'trn_fb_iou': trn_fb_iou, 'val_fb_iou': val_fb_iou}, epoch)
            Logger.tbd_writer.flush()
    Logger.tbd_writer.close()
    Logger.info('==================== Finished Training ====================')
    dist.destroy_process_group()
