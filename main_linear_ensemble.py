from __future__ import print_function

import os
import sys
import argparse
import time

import torch
import torch.backends.cudnn as cudnn

from util import AverageMeter
from util import adjust_learning_rate, warmup_learning_rate, accuracy
from util import set_optimizer, save_model
from networks.ts_models import LinearClassifier, basic_CNN_multihead
from networks.ts_models import basic_CNN_4layer_multihead, basic_CNN_5layer_multihead, basic_CNN_wide_multihead
from networks.resnet_big import SupConResNet_MultiHead_remix
from networks.resnet_multi import SupConResNet_MultiHead
from datautil import osr_splits_inliers
from datautil import get_test_datasets, get_train_datasets

try:
    import apex
    from apex import amp, optimizers
except ImportError:
    pass


def parse_option():
    parser = argparse.ArgumentParser('argument for training')

    parser.add_argument('--print_freq', type=int, default=40,
                        help='print frequency')
    parser.add_argument("--action", type=str, default="trainging_linear",
                        choices=["training_supcon", "trainging_linear",
                                 "testing_known", "testing_unknown", "feature_reading"])
    parser.add_argument('--save_freq', type=int, default=10,
                        help='save frequency')
    parser.add_argument('--batch_size', type=int, default=256,
                        help='batch_size')
    parser.add_argument('--num_workers', type=int, default=16,
                        help='num of workers to use')
    parser.add_argument('--epochs', type=int, default=20,
                        help='number of training epochs')

    # optimization
    parser.add_argument('--learning_rate', type=float, default=0.1,
                        help='learning rate')
    parser.add_argument('--lr_decay_epochs', type=str, default='60,75,90',
                        help='where to decay lr, can be a list')
    parser.add_argument('--lr_decay_rate', type=float, default=0.1,
                        help='decay rate for learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.1,
                        help='weight decay')
    parser.add_argument('--momentum', type=float, default=0.9,
                        help='momentum')

    # model dataset
    parser.add_argument('--model', type=str, default='basic_cnn_multi')
    parser.add_argument("--feat_dim", type=int, default=128)
    parser.add_argument("--ensemble_num", type=int, default=3)
    parser.add_argument("--backbone_model_name", type=str,
                        default="last.pth")
    parser.add_argument("--backbone_model_direct", type=str,
                        default="/save/SupCon/paderborn_models/paderborn_basic_cnn_multi_trail_0_128_512_0.05_0.05_0.05_256_vibration")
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

    # other setting
    parser.add_argument('--cosine', type=bool, default=False,
                        help='using cosine annealing')
    parser.add_argument('--warm', action='store_true',
                        help='warm-up for large batch training')
    parser.add_argument("--seed", type=int, default=0)

    opt = parser.parse_args()

    opt.num_classes = len(osr_splits_inliers[opt.datasets][opt.trail])

    iterations = opt.lr_decay_epochs.split(',')
    opt.lr_decay_epochs = list([])
    for it in iterations:
        opt.lr_decay_epochs.append(int(it))

    opt.main_dir = os.getcwd()
    if opt.backbone_model_direct is not None:
        opt.backbone_model_direct = opt.main_dir + opt.backbone_model_direct
        opt.backbone_model_path = os.path.join(opt.backbone_model_direct, opt.backbone_model_name)
        opt.linear_model_path = os.path.join(opt.backbone_model_direct, "last_linear.pth")
    else:
        opt.backbone_model_path = None

    return opt


def set_model(opt):

    criterion = torch.nn.CrossEntropyLoss()
    classifier = LinearClassifier(feat_dim=opt.feat_dim*opt.ensemble_num, num_classes=opt.num_classes)
    classifier = classifier.cuda()
    criterion = criterion.cuda()

    if opt.model == "basic_cnn_multi":
        model = basic_CNN_multihead(feature_dim=opt.feat_dim, in_channels=opt.num_channels)
    elif opt.model == "basic_cnn_4layer_multi":
        model = basic_CNN_4layer_multihead(feature_dim=opt.feat_dim, in_channels=opt.num_channels)
    elif opt.model == "basic_cnn_5layer_multi":
         model = basic_CNN_5layer_multihead(feature_dim=opt.feat_dim, in_channels=opt.num_channels)
    elif opt.model == "basic_cnn_wide_multi":
         model = basic_CNN_wide_multihead(feature_dim=opt.feat_dim, in_channels=opt.num_channels)
    elif opt.model == "resnet_multi":
        if torch.cuda.device_count() > 1:
            model = SupConResNet_MultiHead_remix(output_dim=opt.out_dim, feat_dim=opt.feat_dim,
                                                 in_channels=opt.num_channels)
        else:
            model = SupConResNet_MultiHead(output_dim=opt.out_dim, feat_dim=opt.feat_dim, in_channels=opt.num_channels)

    ckpt = torch.load(opt.backbone_model_path, map_location='cpu')
    state_dict = ckpt['model']
    new_state_dict = {}
    for k, v in state_dict.items():
        k = k.replace("module.", "")
        new_state_dict[k] = v

    state_dict = new_state_dict
    model = model.cuda()
    model.load_state_dict(state_dict)
    model.eval()

    return model, classifier, criterion


def set_data(opt):
    train_dataset = get_train_datasets(opt)
    test_dataset = get_test_datasets(opt)

    return train_dataset, test_dataset


def train(train_loader, model, classifier, criterion, optimizer, epoch, opt):
    """one epoch training"""
    print("Training start")
    model.eval()
    classifier.train()

    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()

    end = time.time()
    for idx, (images, labels) in enumerate(train_loader):
        data_time.update(time.time() - end)

        images = images.float()
        images = images.cuda(non_blocking=True)
        labels = labels.cuda(non_blocking=True)
        bsz = labels.shape[0]

        # warm-up learning rate
        warmup_learning_rate(opt, epoch, idx, len(train_loader), optimizer)

        # compute loss
        with torch.no_grad():
            features1, features2, features3 = model(images)
            features1, features2, features3 = features1.cuda(non_blocking=True), features2.cuda(non_blocking=True), features3.cuda(non_blocking=True)
            # TODO check the dimension of features
            features = torch.cat((features1, features2, features3), dim=1)

        output = classifier(features)
        loss = criterion(output, labels)

        # update metric
        losses.update(loss.item(), bsz)
        acc = accuracy(output, labels, topk=(1, 5))
        acc1, acc5 = acc[0].item(), acc[1].item()
        top1.update(acc1, bsz)
        top5.update(acc5, bsz)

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
                  'Acc1 {top1.val:.3f} ({top1.avg:.3f})'
                  'Acc5 {top5.val:.3f} ({top5.avg:.3f})'.format(
                epoch, idx + 1, len(train_loader), batch_time=batch_time,
                data_time=data_time, loss=losses, top1=top1, top5=top5))
            sys.stdout.flush()

    return losses.avg, top1.avg, top5.avg


def validate(val_loader, model, classifier, criterion, opt):
    """validation"""
    model.eval()
    classifier.train()

    batch_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()

    with torch.no_grad():
        end = time.time()
        for idx, (images, labels) in enumerate(val_loader):
            images = images.float().cuda()
            labels = labels.cuda()
            bsz = labels.shape[0]

            # forward
            features1, features2, features3 = model(images)
            features = torch.cat((features1, features2, features3), dim=1)
            output = classifier(features)
            loss = criterion(output, labels)

            # update metric
            losses.update(loss.item(), bsz)
            acc = accuracy(output, labels, topk=(1, 5))
            acc1, acc5 = acc[0].item(), acc[1].item()
            top1.update(acc1, bsz)
            top5.update(acc5, bsz)

            # measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()

            if idx % opt.print_freq == 0:
                print('Test: [{0}/{1}]\t'
                      'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                      'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
                      'Acc1 {top1.val:.3f} ({top1.avg:.3f})'
                      'Acc5 {top5.val:.3f} ({top5.avg:.3f})'.format(
                    idx, len(val_loader), batch_time=batch_time,
                    loss=losses, top1=top1, top5=top5))

    return losses.avg, top1.avg, top5.avg


def main():
    opt = parse_option()

    # build data loader
    train_dataset, test_dataset = set_data(opt)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=opt.batch_size, shuffle=True,
                                               num_workers=opt.num_workers, pin_memory=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=opt.batch_size, shuffle=True,
                                              num_workers=opt.num_workers, pin_memory=True)
    # build model and criterion
    model, classifier, criterion = set_model(opt)

    # build optimizer
    optimizer = set_optimizer(opt, classifier)

    best_top1_test_acc = 0
    best_top5_test_acc = 0

    # training routine
    for epoch in range(1, opt.epochs + 1):
        adjust_learning_rate(opt, optimizer, epoch)

        # train for one epoch
        time1 = time.time()
        loss, avg1_train, avg5_train = train(train_loader, model, classifier, criterion,
                                             optimizer, epoch, opt)
        time2 = time.time()
        print('Train epoch {}, total time {:.2f}, accuracy1:{:.2f}, accuracy5:{:.2f}, loss:{:.2f}'.format(
            epoch, time2 - time1, avg1_train, avg5_train, loss))

        loss_test, avg1_test, avg5_test = validate(test_loader, model, classifier, criterion, opt)
        print("test acc1", avg1_test)
        if avg1_test > best_top1_test_acc:
            best_top1_test_acc = avg1_test

        print("test acc5", avg5_test)
        if avg5_test > best_top5_test_acc:
            best_top5_test_acc = avg5_test

    save_file = opt.backbone_model_name.replace(".pth", "_linear") + ".pth"
    save_file = os.path.join(opt.backbone_model_direct, save_file)
    save_model(model=model, linear=classifier, optimizer=optimizer, opt=opt, epoch=epoch, save_file=save_file)
    print("Best top1 accuacy is ", best_top1_test_acc)
    print("Best top5 accuacy is ", best_top5_test_acc)


if __name__ == '__main__':
    main()
