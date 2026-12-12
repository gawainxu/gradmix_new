#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Sun Oct 11 13:57:45 2020

@author: zhi
"""

import os
import argparse
import numpy as np
import random
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from matplotlib.colors import ListedColormap
import matplotlib.colors as mcolors

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import pickle
import torch


def parse_option():
    parser = argparse.ArgumentParser('argument for visulization')
    parser.add_argument("--inlier_features_path", type=str,
                        default="/features/paderborn_basic_cnn_mixup_positive_alpha_40.0_beta_1.0_layersaliencymix_0_SimCLR_1.0_1.0_0.05_trail_0_128_256_4096_none_N15_M07_F04_old_augmented_train")
    parser.add_argument("--outlier_features_path", type=str,
                        default="/features/paderborn_basic_cnn_mixup_positive_alpha_40.0_beta_1.0_layersaliencymix_0_SimCLR_1.0_1.0_0.05_trail_0_128_256_4096_none_N15_M07_F04_old_augmented_test_unknown")
    parser.add_argument("--inlier_features_path1", type=str, default=None)
    parser.add_argument("--outlier_features_path1", type=str, default=None)
    parser.add_argument("--inlier_features_path2", type=str, default=None)
    parser.add_argument("--outlier_features_path2", type=str, default=None)
    parser.add_argument("--num_classes", type=int, default=16)
    parser.add_argument("--save_path", type=str,
                        default="/plots/paderborn_basic_cnn_mixup_positive_alpha_40.0_beta_1.0_layersaliencymix_0_SimCLR_1.0_1.0_0.05_trail_0_128_256_4096_none_N15_M07_F04_old_augmented_test_unknown_tsne.pdf")
    parser.add_argument("--reduced_len", type=int, default=30)
    parser.add_argument("--ensemble_features", type=bool, default=False)
    parser.add_argument("--downsample_ratio", type=int, default=50)

    opt = parser.parse_args()
    opt.main_dir = os.getcwd()
    opt.inlier_features_path = opt.main_dir + opt.inlier_features_path
    opt.save_path = opt.main_dir + opt.save_path
    if opt.outlier_features_path is not None:
        opt.outlier_features_path = opt.main_dir + opt.outlier_features_path

    if opt.inlier_features_path1 is not None:
        opt.inlier_features_path1 = opt.main_dir + opt.inlier_features_path1

    if opt.outlier_features_path1 is not None:
        opt.outlier_features_path1 = opt.main_dir + opt.outlier_features_path1

    if opt.inlier_features_path2 is not None:
        opt.inlier_features_path2 = opt.main_dir + opt.inlier_features_path2

    if opt.outlier_features_path2 is not None:
        opt.outlier_features_path2 = opt.main_dir + opt.outlier_features_path2

    return opt


def sortFeatures(mixedFeatures, labels, num_classes):
    sortedFeatures = []
    for i in range(num_classes):
        sortedFeatures.append([])

    #print("mixedFeatures", np.array(mixedFeatures).shape)

    for i, l in enumerate(labels):
        #print(i, "label", l)
        l = l.item()
        feature = mixedFeatures[i]
        feature = feature.reshape([-1])
        sortedFeatures[l].append(feature)

    # Attention the #samples for each class are different
    return sortedFeatures


def downsample_data(ori_data, downsample_ratio):

    #num_clusters = int(len(ori_data) / downsample_ratio)
    #km = KMeans(n_clusters=num_clusters, random_state=0).fit(ori_data)
    #downsampled_data = km.cluster_centers_

    return ori_data[::downsample_ratio, :]


def pca(inMat, nComponents):
    # It is better to make PCA transformation before tSNE
    pcaFunction = PCA(nComponents)
    outMat = pcaFunction.fit_transform(inMat)

    return outMat


def tSNE(inMat, nComponents):
    """
    The function used to visualize the high-dimensional hyper points
    with t-SNE (t-distributed stochastic neighbor embedding)
    https://towardsdatascience.com/why-you-are-using-t-sne-wrong-502412aab0c0
    https://towardsdatascience.com/visualising-high-dimensional-datasets-using-pca-and-t-sne-in-python-8ef87e7915b
    """

    inEmbedded = TSNE(n_components=nComponents, perplexity=30).fit_transform(inMat)
    return inEmbedded


"""
def feature_evaluation(sorted_features, features_stats):

    # intra similarity
    for features_c in sorted_features
"""


def class_centers(sorted_exemplar_features):
    centers = []
    for exemplar_features_c in sorted_exemplar_features:
        center = np.mean(np.array(exemplar_features_c), axis=0)
        centers.append(center)

    return centers


def center_similarity(testing_features, centers):
    closest_similarities = []
    for idx, testing_feature in enumerate(testing_features):
        similarities = []
        for center in centers:
            similarity = np.matmul(center, testing_feature) / np.linalg.norm(center) / np.linalg.norm(testing_feature)
            similarities.append(similarity)

        closest_similarities.append(np.max(np.array(similarities)))
        print(similarities)

    return closest_similarities


if __name__ == "__main__":

    opt = parse_option()

    with open(opt.inlier_features_path, "rb") as f:
        features_inliers_head, _, labels_inliers = pickle.load(f)  # features_inliers_backbone, _,
        features_inliers_head = np.squeeze(np.array(features_inliers_head))
        # features_inliers_backbone = np.squeeze(np.array(features_inliers_backbone))

    if opt.inlier_features_path1 is not None:
        with open(opt.inlier_features_path1, "rb") as f:
            features_inliers_head1, _, labels_inliers1 = pickle.load(f)
            features_inliers_head1 = np.squeeze(np.array(features_inliers_head1))
        features_inliers_head = np.concatenate((features_inliers_head, features_inliers_head1), axis=1)

        if opt.inlier_features_path2 is not None:
            with open(opt.inlier_features_path2, "rb") as f:
                features_inliers_head2, _, labels_inliers2 = pickle.load(f)
                features_inliers_head2 = np.squeeze(np.array(features_inliers_head2))
            features_inliers_head = np.concatenate((features_inliers_head, features_inliers_head2), axis=1)

    # features_inliers, removed_ind = find_dominant(features_inliers, opt.reduced_len)
    # if opt.ensemble_features is True:
    #   features_inliers_head = np.concatenate((features_inliers_backbone, features_inliers_head), axis=1)
    sorted_features = sortFeatures(features_inliers_head, labels_inliers, opt.num_classes)
    if opt.downsample_ratio is not None:
        fea_dim = features_inliers_head.shape[-1]
        new_features_inlier = np.empty((0, fea_dim))
        new_labels_inlier = np.empty(0)
        for i, c_features in enumerate(sorted_features):
            #print(i)
            c_features = np.array(c_features)
            #print("c_features", c_features.shape)
            downsampled_data = downsample_data(c_features, downsample_ratio=opt.downsample_ratio)
            #print("downsampled_data")
            dawnsampled_label = np.array([int(i)] * len(downsampled_data))
            new_features_inlier = np.concatenate((new_features_inlier, downsampled_data), axis=0)
            new_labels_inlier = np.concatenate((new_labels_inlier, dawnsampled_label), axis=0)

        features_inliers_head = np.squeeze(np.array(new_features_inlier))
        labels_inliers = np.squeeze(np.array(new_labels_inlier))
        #print("features_inliers_head", features_inliers_head.shape)
        #print("labels_inliers", labels_inliers.shape)

    if opt.outlier_features_path is not None:
        with open(opt.outlier_features_path, "rb") as f:
            features_outliers_head, _, labels_outliers = pickle.load(f)
            features_outliers_head = np.squeeze(np.array(features_outliers_head))
            labels_outliers = np.squeeze(np.array(labels_outliers))

        if opt.outlier_features_path1 is not None:
            with open(opt.outlier_features_path1, "rb") as f:
                features_outliers_head1, _, labels_outliers1 = pickle.load(f)
                features_outliers_head1 = np.squeeze(np.array(features_outliers_head1))
                labels_outliers1 = np.squeeze(np.array(labels_outliers1))
            features_outliers_head = np.concatenate((features_outliers_head, features_outliers_head1), axis=1)

            if opt.outlier_features_path2 is not None:
                with open(opt.outlier_features_path2, "rb") as f:
                    features_outliers_head2, _, labels_outliers2 = pickle.load(f)
                    features_outliers_head2 = np.squeeze(np.array(features_outliers_head2))
                    labels_outliers2 = np.squeeze(np.array(labels_outliers2))
                features_outliers_head = np.concatenate((features_outliers_head, features_outliers_head2), axis=1)

        features_outliers_head = np.repeat(features_outliers_head, 1, axis=0)
        labels_outliers = np.repeat(labels_outliers, 1, axis=0)
        features_test = np.concatenate((features_inliers_head, features_outliers_head), axis=0)
        labels_test = np.concatenate((labels_inliers, labels_outliers), axis=0)

    else:
        features_test = features_inliers_head
        labels_test = labels_inliers


    #print(type(features_test), features_test.shape)
    features_SNE = np.empty([0, 2])
    features = pca(np.squeeze(np.array(features_test)), 50)
    features = tSNE(features, 2)
    features_SNE = np.concatenate((features_SNE, features), 0)
    #print("features_SNE", features_SNE.shape)

    # i = np.where(labels_test==1000)[0]
    # features_SNE = features_SNE[i]
    # labels_test = labels_test[i]

    f = {"feature_1": features_SNE[:, 0],
         "feature_2": features_SNE[:, 1],
         "label": labels_test}

    fp = pd.DataFrame(f)

    a4_dims = (8, 6)
    fig, ax = plt.subplots(figsize=a4_dims)

    colors1 = plt.cm.gist_heat_r(np.linspace(0.1, 1, opt.num_classes))
    colors2 = plt.cm.binary(np.linspace(0.99, 1, 1))
    colors = np.vstack((colors1, colors2))
    mymap = mcolors.LinearSegmentedColormap.from_list('my_colormap', colors)

    if opt.outlier_features_path is None:
        color_palette = sns.color_palette("hls", opt.num_classes)
    else:
        color_palette = sns.color_palette("hls", opt.num_classes) + sns.color_palette("Greys", n_colors=opt.num_classes+1)[1:]

    scatter_plot = sns.scatterplot(ax=ax, x="feature_1", y="feature_2", hue="label",
                                   palette=color_palette, data=fp,
                                   legend="brief", alpha=0.5)
    ax.legend(title="label",
              loc="upper center",
              bbox_to_anchor=(0.5, -0.10),
              ncol=8,
              frameon=True,
              columnspacing=1.0,
              handletextpad=0.3,)
    plt.tight_layout()
    
    fig.savefig(opt.save_path)

    """
    https://medium.com/swlh/how-to-create-a-seaborn-palette-that-highlights-maximum-value-f614aecd706b

    'green','orange','brown','blue','red', 'yellow', 'pink', 'purple', 'c', 'grey'
    ,'brown','blue','red', 'yellow', 'pink', 'purple', 'c', 'grey',
                            'rosybrown', 'm', 'y', 'tan', 'lime', 'azure', 'sky', 'darkgreen',
                            'grape', 'jade'

    sns.color_palette("hls", num_classes)
    """