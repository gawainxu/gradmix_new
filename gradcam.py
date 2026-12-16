#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import argparse
import numpy as np
import matplotlib.pyplot as plt


import torch
import torch.nn.functional as F

from networks.resnet_big import SupConResNet
from networks.ts_models import basic_CNN, basic_CNN_dilation
from losses import SupConLoss
from datautil import get_gradcam_datasets
from datautil import LayerTracker, sort_hooks

# https://towardsdatascience.com/grad-cam-in-pytorch-use-of-forward-and-backward-hooks-7eba5e38d569
# https://github.com/jacobgil/pytorch-grad-cam


def parse_option():
    
    parser = argparse.ArgumentParser('argument for grad cam')
    parser.add_argument('--datasets', type=str, default='paderborn')
    parser.add_argument("--num_classes", type=int, default=16)
    parser.add_argument('--data_folder', type=str, default=None)
    parser.add_argument("--num_channels", type=int, default=1)
    parser.add_argument("--split_mode", type=str, default='window')
    parser.add_argument('--win_len', type=int, default=4096)
    parser.add_argument('--split_step', type=int, default=100)
    parser.add_argument("--seperate_conditions", type=str, default="N15_M01_F10")
    parser.add_argument("--data_channel", type=str, default="vibration")
    parser.add_argument("--trail", type=int, default=0)
    parser.add_argument("--crop_length", type=int, default=4096)
    parser.add_argument("--view_mode", type=str, default="none")
    parser.add_argument("--bsz", type=int, default=256)
    
    parser.add_argument('--model', type=str, default="basic_cnn")
    parser.add_argument("--feat_dim", type=int, default=128)
    parser.add_argument("--grad_layers", type=str, default="0")
    parser.add_argument("--action", type=str, default="grad_cam")
    parser.add_argument("--model_path", type=str,
                        default="./save/SupCon/paderborn_models/paderborn_basic_cnn_vanilia__SupCon_trail_0_128_256_4096_none_N15_M01_F10_old_augmented/last.pth")
    parser.add_argument('--method', type=str, default='SimCLR')
    parser.add_argument('--temp', type=float, default=0.05, help='temperature for loss function')
    parser.add_argument("--mode", type=str, default="ssl", choices=["single", "supcon", "sim", "ssl"],
                        help="Mode of the loss function that used to compute the loss")
    parser.add_argument("--use_cuda", type=bool, default=False)
    parser.add_argument("--abstand", type=int, default=400)

    opt = parser.parse_args()
    
    layers = opt.grad_layers.split(",")
    opt.grad_layers = list([])
    for l in layers:
        opt.grad_layers.append(int(l))
        
    opt.main_dir = "./plots/attributions/"
    opt.output_path = opt.main_dir + "/" + opt.model_path.split("/")[-2] + "_" + opt.mode + "_cam/"
    if not os.path.exists(opt.output_path):
        os.makedirs(opt.output_path)

    return opt


class parallel_gradients(torch.nn.Module):

    def __init__(self, model, mode="saliencymix", opt=None):
        super(parallel_gradients, self).__init__()
        self.model = model
        self.opt = opt
        self.tracker = LayerTracker()

        if model =="ResNet18":
            self.encoder = self.model.encoder
        else:
            self.encoder = self.model

        if self.opt.model == "resnet18":
            self.encoder_layers = [self.encoder.layer1[-1], self.encoder.layer2[-1],
                                   self.encoder.layer3[-1], self.encoder.layer4[-1]]
            self.encoder_layer_names = ["encoder.layer1", "encoder.layer2", "encoder.layer3", "encoder.layer4"]
        elif self.opt.model == "basic_cnn":
            self.encoder_layers = [self.encoder.features[0], self.encoder.features[2]]
            self.encoder_layer_names = ["features.0", "features.2"]
        elif self.opt.model == "vgg16" or self.opt.model == "vgg11" or self.opt.model == "vgg_s_bn":
            self.encoder_layers = [self.model.vgg_base.features]
            self.encoder_layer_names = ["vgg_base.features"]

        if mode == "saliencymix":
            self.tracker.register_layer(self.encoder_layer_names[-1], self.encoder_layers[-1])
        elif mode == "layersaliencymix":
            for i in self.opt.grad_layers:
                self.tracker.register_layer(self.encoder_layer_names[i], self.encoder_layers[i])

    def forward(self, x, labels=None):
        
        if self.opt.method == "SimCLR":
            batch_data1, batch_data2 = x
            bsz = batch_data1.shape[0]
            batch_data = torch.cat([batch_data1, batch_data2], dim=0)
            criterion = SupConLoss(temperature=0.05)
            features = self.model(batch_data)
            features1, features2 = torch.split(features, [bsz, bsz], dim=0)
            features = torch.cat([features1.unsqueeze(1), features2.unsqueeze(1)], dim=1)
            loss = criterion(features)
            print("loss ssl", loss)
            loss.backward()
        elif self.opt.method == "SupCon":
            batch_data1, batch_data2 = x
            bsz = batch_data1.shape[0]
            batch_data = torch.cat([batch_data1, batch_data2], dim=0)
            criterion = SupConLoss(temperature=0.05)
            features = self.model(batch_data)
            features1, features2 = torch.split(features, [bsz, bsz], dim=0)
            features = torch.cat([features1.unsqueeze(1), features2.unsqueeze(1)], dim=1)
            loss = criterion(features, labels)
            print("loss sup", loss)
            loss.backward()

        self.tracker.remove_hooks()

        return self.tracker.activations, self.tracker.gradients



def visualize_featuremap(cammaps_simclr, cammaps_supcon, time_wins, idx, opt):
  
    num_wins, win_len = int(time_wins.shape[0]/2), time_wins.shape[1]
    visualization_upgrading = time_wins.max() - time_wins.min()
    cammaps_simclr = cammaps_simclr * visualization_upgrading
    cammaps_supcon = cammaps_supcon * visualization_upgrading
    for n in range(num_wins):
        plt.close("all")
        fig, ax = plt.subplots(figsize=(15, 4.5))
        ax.plot(time_wins[n], label="time window", linewidth=2)
        ax.plot(cammaps_simclr[n], label="cammaps_simclr", linewidth=2)
        ax.plot(cammaps_supcon[n], label="cammaps_supcon", linewidth=2)
        ax.legend() 
        ax.grid(True, alpha=0.3) 
        fig.tight_layout()
        save_path = os.path.join(opt.output_path, str(idx) + "_" + str(n) + ".pdf")
        plt.savefig(save_path)



def attribution_statics(cammaps_simclr, cammaps_supcon):
    
    # check the overlap between the two attribution maps
    win_len = cammaps_simclr.shape[1]
    top_num = int(win_len*0.1)
    
    _, top_indices_simclr = torch.topk(cammaps_simclr, top_num, dim=1)
    _, top_indices_supcon = torch.topk(cammaps_supcon, top_num, dim=1)
    
    matches = top_indices_simclr[:, :, None] == top_indices_supcon[:, None, :]
    n_overlap = matches.any(dim=-1).sum(dim=-1)  # [B]
    overlap_fraction = n_overlap / top_indices_simclr.shape[1]
    
    return torch.mean(overlap_fraction)
    


if __name__ == "__main__":

    opt = parse_option()

    # load model
    if opt.model == "resnet18" or opt.model == "resnet34":
        model = SupConResNet(name=opt.model, feat_dim=opt.feat_dim, in_channels=opt.num_channels)
    elif opt.model == "basic_cnn":
        model = basic_CNN(feature_dim=opt.feat_dim, in_channels=opt.num_channels,
                          num_classes=opt.num_classes)
    elif opt.model == "basic_cnn_dilated":
        model = basic_CNN_dilation(feature_dim=opt.feat_dim, in_channels=opt.num_channels,
                                   num_classes=opt.num_classes, dilations=(1, 8))

    ckpt = torch.load(opt.model_path, map_location='cpu', weights_only=False)
    state_dict = ckpt['model']
    new_state_dict = {}
    for k, v in state_dict.items():
        k = k.replace("module.", "")
        new_state_dict[k] = v
    state_dict = new_state_dict
    model = model.cpu()
    model.load_state_dict(state_dict)
    
    
    dataset = get_gradcam_datasets(opt)
    data_loader = torch.utils.data.DataLoader(dataset, batch_size=opt.bsz, shuffle=False,
                                              num_workers=1, pin_memory=True, sampler=None,
                                              drop_last=True, persistent_workers=True)

    overlap_fractions = []
    for idx, (wins, labels) in enumerate(data_loader):
        print(idx)
        if idx % opt.abstand == 0:
            continue
        
        wins1 = wins[0]
        wins2 = wins[1]
        bsz, l = wins1.shape[0], wins2.shape[2]
        
        opt.method = "SimCLR"
        pg = parallel_gradients(model, mode="layersaliencymix", opt=opt)
        activations, gradients = pg((wins1, wins2))
        activations_list, gradients_list = sort_hooks(activations, gradients)
        
        with torch.no_grad():           
            cammaps_simclr = torch.zeros(1, bsz * 2, l)
            for activations, gradients in zip(activations_list, gradients_list):
                activation_maps = activations * F.relu(gradients)
                cam_layer = torch.sum(activation_maps, dim=1).unsqueeze(0)
                cam_layer_min, cam_layer_max = cam_layer.min(), cam_layer.max()
                norm_cam_layer = (cam_layer - cam_layer_min).div(cam_layer_max - cam_layer_min + 1e-8).data
                cammaps_simclr = cammaps_simclr + F.interpolate(norm_cam_layer, size=l, mode="linear", align_corners=False)

            cammaps_simclr = torch.squeeze(cammaps_simclr)
            cammaps_simclr = cammaps_simclr.cpu()

            
        opt.method = "SupCon"
        pg = parallel_gradients(model, mode="layersaliencymix", opt=opt)
        activations, gradients = pg((wins1, wins2), labels=labels)
        activations_list, gradients_list = sort_hooks(activations, gradients)
        
        with torch.no_grad():           
            cammaps_supcon = torch.zeros(1, bsz * 2, l)
            for activations, gradients in zip(activations_list, gradients_list):
                activation_maps = activations * F.relu(gradients)
                cam_layer = torch.sum(activation_maps, dim=1).unsqueeze(0)
                cam_layer_min, cam_layer_max = cam_layer.min(), cam_layer.max()
                norm_cam_layer = (cam_layer - cam_layer_min).div(cam_layer_max - cam_layer_min + 1e-8).data
                cammaps_supcon = cammaps_supcon + F.interpolate(norm_cam_layer, size=l, mode="linear", align_corners=False)

            cammaps_supcon = torch.squeeze(cammaps_supcon)
            cammaps_supcon = cammaps_supcon.cpu()
        
        
        
        overlap_fraction = attribution_statics(cammaps_simclr, cammaps_supcon)
        #print("overlap fraction between SSL and SupCon", overlap_fraction)
        wins = torch.cat([torch.squeeze(wins1),torch.squeeze(wins2)], dim=0)
        wins = wins.cpu()
        visualize_featuremap(cammaps_simclr, cammaps_supcon, wins, idx, opt)
        
    overlap_fractions.append(overlap_fraction)
    print("Overall mean overlap_fraction is", sum(overlap_fractions)/len(overlap_fractions))
        
            


