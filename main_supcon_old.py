from __future__ import print_function

import os
import sys
import argparse
import time
import math
import pickle
import numpy as np

import torch
import torch.backends.cudnn as cudnn

from util import AverageMeter
from util import adjust_learning_rate
from util import set_optimizer, save_model
from datautil import vanilla_mixup, salient_cutmix, vanilla_cutmix
from datautil import num_inlier_classes_mapping
from networks.ts_models import basic_CNN, basic_CNN_dilation, basic_CNN_3layer, basic_CNN_4layer, basic_CNN_5layer

from losses import SupConLoss
from datautil import get_train_datasets, get_test_datasets

import matplotlib
matplotlib.use('Agg')

try:
    import apex
    from apex import amp, optimizers
except ImportError:
    pass


def parse_option():
    parser = argparse.ArgumentParser('argument for training')

    parser.add_argument('--print_freq', type=int, default=10,
                        help='print frequency')
    parser.add_argument('--save_freq', type=int, default=50,
                        help='save frequency')
    parser.add_argument('--batch_size', type=int, default=256,
                        help='batch_size')
    parser.add_argument('--num_workers', type=int, default=0,
                        help='num of workers to use')
    parser.add_argument('--epochs', type=int, default=100,
                        help='number of training epochs')
    parser.add_argument("--grad_splits", type=int, default=1)

    # optimization
    parser.add_argument('--learning_rate', type=float, default=0.00001,
                        help='learning rate')
    parser.add_argument('--lr_decay_epochs', type=str, default='1000',
                        help='where to decay lr, can be a list')
    parser.add_argument('--lr_decay_rate', type=float, default=0.1,
                        help='decay rate for learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                        help='weight decay')
    parser.add_argument('--momentum', type=float, default=0.9,
                        help='momentum')

    # model dataset
    parser.add_argument('--model', type=str, default='basic_cnn')
    parser.add_argument("--last_model_path", type=str, default=None)
    parser.add_argument('--datasets', type=str, default='paderborn')
    parser.add_argument('--data_folder', type=str, default=None)
    parser.add_argument("--num_channels", type=int, default=1)
    parser.add_argument("--split_mode", type=str, default='window')
    parser.add_argument('--win_len', type=int, default=4096)
    parser.add_argument('--split_step', type=int, default=100)
    parser.add_argument("--seperate_conditions", type=str, default="all")
    parser.add_argument("--data_channel", type=str, default="vibration")
    parser.add_argument("--trail", type=int, default=0)
    parser.add_argument("--crop_length", type=int, default=4096)
    parser.add_argument("--view_mode", type=str, default="scale_noise")

    # method
    parser.add_argument('--method', type=str, default='SimCLR',
                        choices=['SupCon', 'SimCLR', "SimCLR_CE", "MoCo"], help='choose method')
    parser.add_argument("--method_gama", type=float, default=1.0)
    parser.add_argument("--method_lam", type=float, default=0.5)
    parser.add_argument("--action", type=str, default="training_supcon",
                        choices=["training_supcon", "trainging_linear", "testing_known", "testing_unknown", "feature_reading"])

    # temperature
    parser.add_argument('--temp', type=float, default=0.05, help='temperature for loss')

    # other setting
    parser.add_argument('--cosine', action='store_true',
                        help='using cosine annealing')
    parser.add_argument('--syncBN', action='store_true',
                        help='using synchronized batch normalization')
    parser.add_argument('--warm', action='store_true',
                        help='warm-up for large batch training')
    parser.add_argument("--architecture", type=str, default="single", choices=["single", "multi"])
    parser.add_argument("--feat_dim", type=int, default=128)
    parser.add_argument("--grad_layers", type=str, default="0")
    parser.add_argument("--old_augmented", type=int, default=1)
    parser.add_argument("--supcon_aug", type=int, default=0)
    parser.add_argument("--ssl_aug_abl", type=int, default=0)
    parser.add_argument("--frozen_layers", type=int, default=-1)
    parser.add_argument("--ratio_mean", type=float, default=0.5)
    
    # moco parameters
    parser.add_argument("--K", type=int, default=4096, help="buffer size in moco")
    parser.add_argument("--momentum_moco", type=float, default=0.999)

    # mixup parameters
    parser.add_argument("--mixup_positive", type=bool, default=True)
    parser.add_argument("--positive_method", type=str, default="layersaliencymix",
                        choices=["max_similarity", "min_similarity", "random", "prob_similarity", "reverse",
                                 "saliencymix", "layersaliencymix", "cutmix", "cv2saliency"])
    parser.add_argument("--alpha_vanilla", type=float, default=10)
    parser.add_argument("--beta_vanilla", type=float, default=1)
    parser.add_argument("--augmentation_method", type=str, default="vanilia", 
                        choices=["vanilia", "mixup_negative", "mixup_positive", "mixup_hybrid", "mixup_vanilla", "mixup_vanilla_features"])
    parser.add_argument("--use_cuda", type=bool, default=True)

    opt = parser.parse_args()

    # set the path according to the environment
    if opt.data_folder is None:
        opt.data_folder = '../datasets/'
    opt.model_path = './save/SupCon/{}_models'.format(opt.datasets)
    print("opt.model_path", opt.model_path)
    if not os.path.isdir(opt.model_path):
        os.mkdir(opt.model_path)

    iterations = opt.lr_decay_epochs.split(',')
    opt.lr_decay_epochs = list([])
    for it in iterations:
        opt.lr_decay_epochs.append(int(it))

    opt.model_name = opt.datasets + "_" + opt.model
    
    if opt.augmentation_method == "mixup_positive":
        opt.model_name += "_mixup_positive_" + "alpha_" + str(opt.alpha_vanilla) + "_beta_" + str(opt.beta_vanilla) + "_" + opt.positive_method + "_" + opt.grad_layers
    elif opt.augmentation_method == "vanilia":
        opt.model_name += "_vanilia_"

    if opt.method == "SupCon":
        opt.model_name += "_SupCon_" + str(opt.temp) + "_"
    elif opt.method == "SimCLR":
        opt.model_name += "_SimCLR_" + str(opt.method_gama) + "_" + str(opt.method_lam) + "_" + str(opt.temp) + "_"
    elif opt.method == "SimCLR_CE":
        opt.model_name += "_SimCLR_CE_" + str(opt.method_lam) + "_"

    opt.model_name += ('trail_{}'.format(opt.trail) + "_" + str(opt.feat_dim) + "_"
                       + str(opt.batch_size) + "_" + str(opt.win_len) + "_" + opt.view_mode
                       + "_" + opt.seperate_conditions + "_" + str(opt.ratio_mean))

    if opt.old_augmented:
        opt.model_name += "_old_augmented"

    if opt.supcon_aug:
        opt.model_name += "_supcon_aug"

    if opt.ssl_aug_abl:
        opt.model_name += "_ssl_aug_abl"

    # warm-up for large-batch training,
    if opt.batch_size > 256:
        opt.warm = True
    if opt.warm:
        opt.model_name = '{}_warm'.format(opt.model_name)
        opt.warmup_from = 0.01
        opt.warm_epochs = 10
        if opt.cosine:
            opt.model_name = '{}_cosine'.format(opt.model_name)
            eta_min = opt.learning_rate * (opt.lr_decay_rate ** 3)
            opt.warmup_to = eta_min + (opt.learning_rate - eta_min) * (
                    1 + math.cos(math.pi * opt.warm_epochs / opt.epochs)) / 2
        else:
            opt.warmup_to = opt.learning_rate

    opt.save_folder = os.path.join(opt.model_path, opt.model_name)
    if not os.path.isdir(opt.save_folder):
        os.makedirs(opt.save_folder)
    
    opt.num_classes = num_inlier_classes_mapping[opt.datasets]
    
    layers = opt.grad_layers.split(",")
    opt.grad_layers = list([])
    for l in layers:
        opt.grad_layers.append(int(l))

    return opt


def set_loader(opt):
    # construct data loader

    train_dataset = get_train_datasets(opt)
    test_dataset = get_test_datasets(opt)

    train_sampler = None
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=opt.batch_size, shuffle=True,
                                                num_workers=opt.num_workers, pin_memory=True, sampler=train_sampler, drop_last=True,
                                                persistent_workers = False)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=1,
                                              shuffle=False, num_workers=opt.num_workers, pin_memory=True,
                                              sampler=train_sampler, drop_last=True, persistent_workers=False)

    return train_loader, test_loader


def set_model(opt):

    if opt.model == "basic_cnn":
        model = basic_CNN(feature_dim=opt.feat_dim, in_channels=opt.num_channels,
                          num_classes=opt.num_classes)
        linear = None
    elif opt.model == "basic_cnn_dilated":
        model = basic_CNN_dilation(feature_dim=opt.feat_dim, in_channels=opt.num_channels,
                                   num_classes=opt.num_classes, dilations=(1, 8))
        linear = None
    elif opt.model == "basic_cnn_3layer":
        model = basic_CNN_3layer(feature_dim=opt.feat_dim, in_channels=opt.num_channels,
                                 num_classes=opt.num_classes)
    elif opt.model == "basic_cnn_4layer":
         model = basic_CNN_4layer(feature_dim=opt.feat_dim, in_channels=opt.num_channels,
                                  num_classes=opt.num_classes)
    elif opt.model == "basic_cnn_5layer":
         model = basic_CNN_5layer(feature_dim=opt.feat_dim, in_channels=opt.num_channels,
                                  num_classes=opt.num_classes)
    linear = None

    if opt.method == "SimCLR_CE":
        criterion1 = torch.nn.CrossEntropyLoss()
        criterion2 = SupConLoss(temperature=opt.temp)
    else:
        criterion1 = SupConLoss(temperature=opt.temp)
        criterion2 = SupConLoss(temperature=opt.temp)

    if opt.last_model_path is not None:
        print("model loaded")
        load_model(opt, model)

    # enable synchronized Batch Normalization
    if opt.syncBN:
        model = apex.parallel.convert_syncbn_model(model)

    if torch.cuda.is_available() and opt.use_cuda is True:
        
        if torch.cuda.device_count() > 1:
            model.encoder = torch.nn.DataParallel(model.encoder)
    
        model = model.cuda()
        if criterion1 is not None:
            criterion1 = criterion1.cuda()
        if criterion2 is not None:
            criterion2 = criterion2.cuda()
        cudnn.benchmark = True

    return model, linear, criterion1, criterion2


def load_model(opt, model=None):

    ckpt = torch.load(opt.last_model_path, map_location='cpu')
    state_dict = ckpt['model']

    new_state_dict = {}
    for k, v in state_dict.items():
        k = k.replace("module.", "")
        new_state_dict[k] = v

    state_dict = new_state_dict
    model.load_state_dict(state_dict)
    if torch.cuda.is_available() and opt.use_cuda is True:
        model.cuda()
    model.eval()

    return model


def train(train_loader, model, linear, criterion1, criterion2, optimizer, epoch, opt):
    """one epoch training"""
    model.train()

    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    losses_ssl = AverageMeter()
    losses_sup = AverageMeter()
    losses1 = AverageMeter()
    losses2 = AverageMeter()
    losses_ssl_mix = AverageMeter()
    losses_supcon_mix = AverageMeter()

    end = time.time()
    loss_sl_grad = []
    loss_ssl_grad = []


    for idx, (images, labels) in enumerate(train_loader):

        if images is None:
            continue

        data_time.update(time.time() - end)
        images1 = images[0]
        images2 = images[1]
        images = torch.cat([images1, images2], dim=0)

        if torch.cuda.is_available() and opt.use_cuda is True:
            images = images.cuda(non_blocking=True)
            images1 = images1.cuda(non_blocking=True)
            images2 = images2.cuda(non_blocking=True)
            labels = labels.cuda(non_blocking=True)
       
        bsz = labels.shape[0]

        # warm-up learning rate
        #warmup_learning_rate(opt, epoch, idx, len(train_loader), optimizer)
            
        if opt.method == 'SupCon':
            features = model(images)
            features1, features2 = torch.split(features, [bsz, bsz], dim=0)
            features = torch.cat([features1.unsqueeze(1), features2.unsqueeze(1)], dim=1)
            loss1 = criterion1(features, labels)
            loss = loss2 = loss1
            loss_sup = loss
            loss_ssl = torch.tensor([0])

            if opt.mixup_positive:
                if opt.positive_method == "cutmix" or opt.positive_method == "snapmix":
                    mixed_positive_samples1, mixed_positive_samples2, lam = vanilla_cutmix(images1, images2, opt)
                elif opt.positive_method == "saliencymix":
                    mixed_positive_samples1, mixed_positive_samples2, lam = salient_cutmix(images1, images2, model, opt)
                elif opt.positive_method == "layersaliencymix":
                    mixed_positive_samples1, mixed_positive_samples2, lam = salient_cutmix(images1, images2, model, opt)
                elif opt.positive_method == "cv2saliency":
                    mixed_positive_samples1, mixed_positive_samples2, lam = salient_cutmix(images1, images2, model, opt)
                else:
                    mixed_positive_samples1, mixed_positive_samples2, labels_new, lam = vanilla_mixup(images1, images2, labels, alpha=opt.alpha_vanilla,
                                                                                                      beta=opt.beta_vanilla, mode=opt.positive_method,
                                                                                                      encoder=model)

                mixed_positive_samples = torch.cat([mixed_positive_samples1, mixed_positive_samples2], dim=0)
                mixed_positive_features = model(mixed_positive_samples)
                mixed_positive_features1, mixed_positive_features2 = torch.split(mixed_positive_features,
                                                                                     [bsz, bsz], dim=0)
                mixed_positive_features = torch.cat(
                        [mixed_positive_features1.unsqueeze(1), mixed_positive_features2.unsqueeze(1)], dim=1)
                loss_supcon_mix = criterion1(features, labels=labels,
                                             features_positive=mixed_positive_features)  # criterion1(mixed_positive_features) #  !!!!!!!!!! TODO

                if opt.old_augmented:
                    loss_sup = loss_sup + lam * loss_supcon_mix
                    losses_supcon_mix.update(loss_supcon_mix.detach().cpu().item())

        elif opt.method == 'SimCLR':
            features = model(images)
            features1, features2 = torch.split(features, [bsz, bsz], dim=0)
            features = torch.cat([features1.unsqueeze(1), features2.unsqueeze(1)], dim=1)

            loss_sup = loss1 = criterion2(features, labels)
            loss_ssl = loss2 = criterion1(features)
            losses_ssl.update(loss_ssl.detach().cpu().item())
            losses_sup.update(loss_sup.detach().cpu().item())

            if opt.mixup_positive:
                if opt.positive_method == "cutmix" or opt.positive_method == "snapmix":
                    mixed_positive_samples1, mixed_positive_samples2, lam = vanilla_cutmix(images1, images2, opt)
                elif opt.positive_method == "saliencymix":
                    mixed_positive_samples1, mixed_positive_samples2, lam = salient_cutmix(images1, images2, model, opt)
                elif opt.positive_method == "layersaliencymix":
                    mixed_positive_samples1, mixed_positive_samples2, lam = salient_cutmix(images1, images2, model, opt)
                elif opt.positive_method == "cv2saliency":
                    mixed_positive_samples1, mixed_positive_samples2, lam = salient_cutmix(images1, images2, model, opt)
                else:
                    mixed_positive_samples1, mixed_positive_samples2, labels_new, lam = vanilla_mixup(images1,
                                                                                                          images2,
                                                                                                          labels,
                                                                                                          alpha=opt.alpha_vanilla,
                                                                                                          beta=opt.beta_vanilla,
                                                                                                          mode=opt.positive_method,
                                                                                                          encoder=model)

                mixed_positive_samples = torch.cat([mixed_positive_samples1, mixed_positive_samples2], dim=0)
                mixed_positive_features = model(mixed_positive_samples)
                mixed_positive_features1, mixed_positive_features2 = torch.split(mixed_positive_features,
                                                                                     [bsz, bsz], dim=0)
                mixed_positive_features = torch.cat(
                        [mixed_positive_features1.unsqueeze(1), mixed_positive_features2.unsqueeze(1)], dim=1)
                loss_ssl_mix = criterion1(features,
                                            features_positive=mixed_positive_features)  # criterion1(mixed_positive_features) #  !!!!!!!!!! TODO maybe it is too hard to find the similarities here
                losses_ssl_mix.update(loss_ssl_mix)

                if opt.supcon_aug:
                    loss_supcon_mix = criterion2(features, labels, features_positive=mixed_positive_features)
                    loss_sup = loss1 = loss_sup + lam * loss_supcon_mix
                    losses_supcon_mix.update(loss_supcon_mix.detach().cpu().item())

                if opt.old_augmented:
                    loss_ssl = loss_ssl + lam * loss_ssl_mix
                elif opt.ssl_aug_abl:
                    loss_ssl = loss_ssl
                else:
                    loss_ssl = loss2 = loss_ssl_mix
                losses_ssl_mix.update(loss_ssl_mix.detach().cpu().item())

            loss = opt.method_gama * loss_sup + opt.method_lam * loss_ssl

        elif opt.method == 'SimCLR_SSL':
            features = model(images)
            features1, features2 = torch.split(features, [bsz, bsz], dim=0)
            features = torch.cat([features1.unsqueeze(1), features2.unsqueeze(1)], dim=1)

            loss_ssl = loss1 = criterion1(features)
            losses_ssl.update(loss_ssl.detach().cpu().item())

            if opt.mixup_positive:
                if opt.positive_method == "cutmix" or opt.positive_method == "snapmix":
                    mixed_positive_samples1, mixed_positive_samples2, lam = vanilla_cutmix(images1, images2, opt)
                elif opt.positive_method == "saliencymix":
                    mixed_positive_samples1, mixed_positive_samples2, lam = salient_cutmix(images1, images2, model, opt)
                elif opt.positive_method == "layersaliencymix":
                    mixed_positive_samples1, mixed_positive_samples2, lam = salient_cutmix(images1, images2, model, opt)
                elif opt.positive_method == "cv2saliency":
                    mixed_positive_samples1, mixed_positive_samples2, lam = salient_cutmix(images1, images2, model, opt)
                else:
                    mixed_positive_samples1, mixed_positive_samples2, labels_new, lam = vanilla_mixup(images1,
                                                                                                          images2,
                                                                                                          labels,
                                                                                                          alpha=opt.alpha_vanilla,
                                                                                                          beta=opt.beta_vanilla,
                                                                                                          mode=opt.positive_method,
                                                                                                          encoder=model)

                mixed_positive_samples = torch.cat([mixed_positive_samples1, mixed_positive_samples2], dim=0)
                mixed_positive_features = model(mixed_positive_samples)
                mixed_positive_features1, mixed_positive_features2 = torch.split(mixed_positive_features,
                                                                                     [bsz, bsz], dim=0)
                mixed_positive_features = torch.cat(
                        [mixed_positive_features1.unsqueeze(1), mixed_positive_features2.unsqueeze(1)], dim=1)
                loss_ssl_mix = criterion1(features,
                                            features_positive=mixed_positive_features)  # criterion1(mixed_positive_features) #  !!!!!!!!!! TODO maybe it is too hard to find the similarities here
                losses_ssl_mix.update(loss_ssl_mix)

                if opt.old_augmented:
                    loss_ssl = loss_ssl + lam * loss_ssl_mix
                elif opt.ssl_aug_abl:
                    loss_ssl = loss_ssl
                else:
                    loss_ssl = loss2 = loss_ssl_mix
                losses_ssl_mix.update(loss_ssl_mix.detach().cpu().item())

            loss = loss_ssl

        elif opt.method == 'SimCLR_CE':
            features, logits = model(images, return_embedding=False)
            labels_linear = torch.cat((labels, labels), 0)
            features1, features2 = torch.split(features, [bsz, bsz], dim=0)
            features = torch.cat([features1.unsqueeze(1), features2.unsqueeze(1)], dim=1)
            loss_sup = loss1 = criterion1(logits, labels_linear)
            loss_ssl = loss2 = criterion2(features)
            loss = opt.method_gama * loss_sup + opt.method_lam * loss_ssl

            losses_ssl.update(loss_ssl.detach().cpu().item())
            losses_sup.update(loss_sup.detach().cpu().item())

        else:
            raise ValueError('contrastive method not supported: {}'.
                             format(opt.method))

        # update metric
        losses.update(loss.detach().cpu().item(), bsz)
        losses1.update(loss_sup.detach().cpu().item(), bsz)
        losses2.update(loss_ssl.detach().cpu().item(), bsz)

        # SGD
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        # print info
        if (idx + 1) % opt.print_freq == 0:
            print('Train: [{0}][{1}/{2}]\t'
                  'BT {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                  'DT {data_time.val:.3f} ({data_time.avg:.3f})\t'
                  'loss {loss.val:.3f} ({loss.avg:.3f})\t'
                  "loss1 {loss1.val:.3f} ({loss1.avg:.3f})\t"
                  "loss2 {loss2.val:.3f} ({loss2.avg:.3f})\t".format(
                   epoch, idx + 1, len(train_loader), batch_time=batch_time,
                   data_time=data_time, loss=losses, loss1=losses1, loss2=losses2))
            if opt.method == "SimCLR":
                print("loss_ssl {loss_ssl.val:.3f} ({loss_ssl.avg:.3f})\t"
                      "loss_sup {loss_sup.val:.3f} ({loss_sup.avg:.3f})\t".format(
                        loss_ssl=losses_ssl, loss_sup=losses_sup))
                if opt.mixup_positive:
                    print("loss_ssl_mix {loss_ssl_mix.val:.3f} ({loss_ssl_mix.avg:.3f})\t".format(
                           loss_ssl_mix=losses_ssl_mix))
            if opt.method == "SimCLR_CE":
                print("loss_ssl {loss_ssl.val:.3f} ({loss_ssl.avg:.3f})\t"
                      "loss_sup {loss_ce.val:.3f} ({loss_ce.avg:.3f})\t".format(
                        loss_ssl=losses_ssl, loss_ce=losses_sup))
            sys.stdout.flush()

    return (losses.avg, losses1.avg, losses2.avg), (loss_ssl_grad, loss_sl_grad)


def validate(vali_loader, model, linear, criterion1, criterion2, epoch, opt):
    """one epoch training"""

    model.eval()
    losses = AverageMeter()
    losses_ssl = AverageMeter()
    losses_sup = AverageMeter()
    losses1 = AverageMeter()
    losses2 = AverageMeter()

    end = time.time()
    ious_epoch = []

    for idx, (images, labels) in enumerate(vali_loader):

        if images is None:
            continue

        images1 = images[0]
        images2 = images[1]

        if opt.method == "SimCLR_CE":
            image3 = images[2]

        images = torch.cat([images1, images2], dim=0)

        if torch.cuda.is_available() and opt.use_cuda is True:
            images = images.cuda(non_blocking=True)
            images1 = images1.cuda(non_blocking=True)
            images2 = images2.cuda(non_blocking=True)
            labels = labels.cuda(non_blocking=True)

        bsz = labels.shape[0]

        if linear is not None:
            labels_linear = labels  # torch.cat([labels, labels], dim=0)
            if torch.cuda.is_available() and opt.use_cuda is True:
                image3 = image3.cuda(non_blocking=True)
            # labels_linear = labels_linear.cuda(non_blocking=True)
            logits = linear(model.encoder(image3))

        if opt.method == 'SupCon':

            features = model(images)
            features1, features2 = torch.split(features, [bsz, bsz], dim=0)
            features = torch.cat([features1.unsqueeze(1), features2.unsqueeze(1)], dim=1)
            loss1 = criterion1(features, labels)
            loss = loss2 = loss1

        elif opt.method == 'SimCLR':
            features = model(images)
            features1, features2 = torch.split(features, [bsz, bsz], dim=0)
            features = torch.cat([features1.unsqueeze(1), features2.unsqueeze(1)], dim=1)

            loss_sup = loss1 = criterion2(features, labels)
            loss_ssl = loss2 = criterion1(features)

            if opt.mixup_positive:
                losses_ssl_mix = AverageMeter()
                if opt.positive_method == "cutmix" or opt.positive_method == "snapmix":
                    mixed_positive_samples1, mixed_positive_samples2, lam = vanilla_cutmix(images1, images2, opt)
                elif opt.positive_method == "saliencymix":
                    mixed_positive_samples1, mixed_positive_samples2, lam = salient_cutmix(images1, images2, model,
                                                                                               opt)
                elif opt.positive_method == "layersaliencymix":
                    mixed_positive_samples1, mixed_positive_samples2, lam, ious = salient_cutmix(images1, images2,
                                                                                                     model, opt)
                elif opt.positive_method == "cv2saliency":
                    mixed_positive_samples1, mixed_positive_samples2, lam = salient_cutmix(images1, images2, model,
                                                                                               opt)
                else:
                    mixed_positive_samples1, mixed_positive_samples2, labels_new, lam = vanilla_mixup(images1,
                                                                                                          images2,
                                                                                                          labels,
                                                                                                          alpha=opt.alpha_vanilla,
                                                                                                          beta=opt.beta_vanilla,
                                                                                                          mode=opt.positive_method,
                                                                                                          encoder=model)

                mixed_positive_samples = torch.cat([mixed_positive_samples1, mixed_positive_samples2], dim=0)
                mixed_positive_features = model(mixed_positive_samples)
                mixed_positive_features1, mixed_positive_features2 = torch.split(mixed_positive_features,
                                                                                     [bsz, bsz],
                                                                                     dim=0)
                mixed_positive_features = torch.cat(
                        [mixed_positive_features1.unsqueeze(1), mixed_positive_features2.unsqueeze(1)], dim=1)
                loss_ssl_mix = criterion1(features,
                                              features_positive=mixed_positive_features)  # no criterion1(mixed_positive_features) since the patched areas are still the same
                if opt.old_augmented:
                    loss_ssl = loss_ssl + lam * loss_ssl_mix
                else:
                    loss_ssl = loss2 = loss_ssl_mix
                losses_ssl_mix.update(loss_ssl_mix.detach().cpu().item())

            loss = opt.method_gama * loss_sup + opt.method_lam * loss_ssl
            losses_ssl.update(loss_ssl.detach().cpu().item())
            losses_sup.update(loss_sup.detach().cpu().item())
            ious_epoch.append(ious)

        elif opt.method == 'SimCLR_CE':
            features = model(images)
            features1, features2 = torch.split(features, [bsz, bsz], dim=0)
            features = torch.cat([features1.unsqueeze(1), features2.unsqueeze(1)], dim=1)
            loss_ce = loss1 = criterion2(logits, labels_linear)
            loss_ssl = loss2 = criterion1(features)
            loss = opt.method_gama * loss_ce + opt.method_lam * loss_ssl

            losses_ssl.update(loss_ssl.detach().cpu().item())
            losses_sup.update(loss_ce.detach().cpu().item())

        else:
            raise ValueError('contrastive method not supported: {}'.
                             format(opt.method))

        # update metric
        losses.update(loss.detach().cpu().item(), bsz)
        losses1.update(loss1.detach().cpu().item(), bsz)
        losses2.update(loss2.detach().cpu().item(), bsz)

        # print info
        if (idx + 1) % 100 == 0:
            print('Train: [{0}][{1}/{2}]\t'
                  'loss_vali {loss.val:.3f} ({loss.avg:.3f})\t'
                  "loss1_vali {loss1.val:.3f} ({loss1.avg:.3f})\t"
                  "loss2_vali {loss2.val:.3f} ({loss2.avg:.3f})\t".format(
                epoch, idx + 1, len(vali_loader), loss=losses, loss1=losses1, loss2=losses2))
            if opt.method == "SimCLR":
                print("loss_ssl_vali {loss_ssl.val:.3f} ({loss_ssl.avg:.3f})\t"
                      "loss_sup_vali {loss_sup.val:.3f} ({loss_sup.avg:.3f})\t".format(
                    loss_ssl=losses_ssl, loss_sup=losses_sup))
                if opt.mixup_positive:
                    print("loss_ssl_mix_vali {loss_ssl_mix.val:.3f} ({loss_ssl_mix.avg:.3f})\t".format(
                        loss_ssl_mix=losses_ssl_mix))
            if opt.method == "SimCLR_CE":
                print("loss_ssl_vali {loss_ssl.val:.3f} ({loss_ssl.avg:.3f})\t"
                      "loss_sup_vali {loss_ce.val:.3f} ({loss_ce.avg:.3f})\t".format(
                    loss_ssl=losses_ssl, loss_ce=losses_sup))
            sys.stdout.flush()

    return (losses.avg, losses1.avg, losses2.avg), ious_epoch


def main():
    opt = parse_option()

    # build data loader
    train_loader, test_loader = set_loader(opt)

    # build model and criterion
    model, linear, criterion1, criterion2 = set_model(opt)

    # build optimizer
    optimizer = set_optimizer(opt, model)

    losses = []
    losses_vali = []

    # training routine
    for epoch in range(0, opt.epochs):
        adjust_learning_rate(opt, optimizer, epoch)

        # train for one epoch
        time1 = time.time()
        loss, grads = train(train_loader, model, linear, criterion1, criterion2, optimizer, epoch, opt)
        #loss_vali = validate(test_loader, model, linear, criterion1, criterion2, epoch, opt)
        time2 = time.time()
        print('epoch {}, total time {:.2f}'.format(epoch, time2 - time1))

        losses.append(loss)
        #losses_vali.append(loss_vali)
        #all_ious_vali.append(ious_epoch_vali)

        if epoch % opt.save_freq == 0:
            save_file = os.path.join(
                opt.save_folder, 'ckpt_epoch_{epoch}.pth'.format(epoch=epoch))
            save_model(model, linear, optimizer, opt, epoch, save_file)


    # save the last model
    save_file = os.path.join(
        opt.save_folder, 'last.pth')
    save_model(model, linear, optimizer, opt, opt.epochs, save_file)
    with open(os.path.join(opt.save_folder, "loss_" + str(opt.trail)), "wb") as f:
         pickle.dump((losses, losses_vali), f)


if __name__ == '__main__':
    main()
