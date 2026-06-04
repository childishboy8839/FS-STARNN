# -*- coding: utf-8 -*-
"""
Created on Sat Jan 30 13:34:11 2021

@author: wzhangcd
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
from torch.nn.modules.module import Module

import math
import numpy as np
import pandas as pd

import sys

sys.path.append('./lib/')
from lib.pkl_process import *
from lib.utils import get_adjacency_matrix, load_graphdata_channel_my, compute_val_loss_sttn, masked_mape_np, \
    re_normalization, max_min_normalization, re_max_min_normalization

from time import time
import shutil
import argparse
import configparser
from tensorboardX import SummaryWriter
import os

from ST_Transformer_new import STTransformer, FinalModel  # STTN model with linear layer to get positional embedding
from ST_Transformer_new_sinembedding import \
    FinalModel_sinembedding  # STTN model with sin()/cos() to get positional embedding, the same as "Attention is all your need"
from FS_STTransformer import FS_ST_Transformer

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error


def predict_and_save_results_my(net, data_loader, data_target_tensor, global_step, _mean, _std, params_path, type):
    '''

    :param net: nn.Module
    :param data_loader: torch.utils.data.utils.DataLoader
    :param data_target_tensor: tensor
    :param epoch: int
    :param _mean: (1, 1, 3, 1)
    :param _std: (1, 1, 3, 1)
    :param params_path: the path for saving the results
    :return:
    '''
    net.train(False)  # ensure dropout layers are in test mode

    with torch.no_grad():

        data_target_tensor = data_target_tensor.cpu().numpy()

        loader_length = len(data_loader)  # nb of batch
        
#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
        
        # 新增speed的input和predict列表
        ############speed_prediction = []  # 存储所有batch的output
        speed_input = []  # 存储所有batch的input

        ############flow_prediction = []  # 存储所有batch的output
        flow_input = []  # 存储所有batch的input
        
        # 新增integration的input
        integration_prediction= []
        integration_input = []
#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

        for batch_index, batch_data in enumerate(data_loader):

            # b,n,3,t ;     b,n,3,t
            encoder_inputs, labels = batch_data
            print('encoder_inputs',encoder_inputs.shape)
            # input.append(encoder_inputs[:, :, 0:1].cpu().numpy())  # (batch, T', 1)
            # encoder_inputs[:, :, 0, :] => b, n, t
            
            flow_input.append(encoder_inputs[:, :, 0, :].cpu().numpy())  # (batch, T', 1)
            # 新增速度
            speed_input.append(encoder_inputs[:, :, -2, :].cpu().numpy())  # (batch, T', 1)
            
            integration_input.append(encoder_inputs[:, :, -1, :].cpu().numpy())  # (batch, T', 1) #++++++++++++++++++++++++++++++++

            # b,n,t  ; b,n,t
            
            
            ############flow_outputs, speed_outputs = net(encoder_inputs.permute(0, 2, 1, 3))

            ############flow_prediction.append(flow_outputs.detach().cpu().numpy())
            # 新增速度
            ############speed_prediction.append(speed_outputs.detach().cpu().numpy())
            
            integration_outputs = net(encoder_inputs.permute(0, 2, 1, 3)) #+++++++++++++++++++++++++++++++++++++++++++++++++++++++

            integration_outputs = torch.max(F.softmax(integration_outputs, dim=1), 1)[1] #(32,170,12)

            integration_prediction.append(integration_outputs.detach().cpu().numpy()) #+++++++++++++++++++++++++++++++++++++++++++
            
            

            if batch_index % 100 == 0:
                print('predicting data set batch %s / %s' % (batch_index + 1, loader_length))
       
        
        flow_input = np.concatenate(flow_input, 0)
        # 新增速度
        speed_input = np.concatenate(speed_input, 0)
     
        integration_input = np.concatenate(integration_input, 0)
        # 测试集时，需要逆归一化
        #  _mean, _std (1,1,3,1) --> 1,1,1
        
        
        flow_input = re_normalization(flow_input, _mean[:, :, 0, :], _std[:, :, 0, :])
        speed_input = re_normalization(speed_input, _mean[:, :, -2, :], _std[:, :, -2, :])

        ####flow_prediction = np.concatenate(flow_prediction, 0)  # (batch, T', 1)
        ####speed_prediction = np.concatenate(speed_prediction, 0)  # (batch, T', 1)
      
        integration_input = re_normalization(integration_input, _mean[:, :, -1, :], _std[:, :, -1, :])

        integration_prediction = np.concatenate(integration_prediction, 0)  # (batch, T', 1)
        

        print('integration_input:', integration_input.shape)
        print('integration_prediction:', integration_prediction.shape)
        print('=================================')
        #print('speed_input:', speed_input.shape) 
        #print('speed_prediction:', speed_prediction.shape)
        #print('=================================')
        print('data_target_tensor:', data_target_tensor.shape)   # (??, 307, 3, 12)
        output_filename = os.path.join(params_path, 'output_epoch_%s_%s' % (global_step, type))
        # np.savez(output_filename, input=input, prediction=prediction, data_target_tensor=data_target_tensor)
        np.savez(output_filename, integration_input=integration_input, integration_prediction=integration_prediction,
                   data_target_tensor=data_target_tensor)

        # 计算误差
        integration_excel_list = []
        # 新增速度预测的计算误差
        #speed_excel_list = []

        prediction_length = integration_prediction.shape[2]

        for i in range(prediction_length):
            assert data_target_tensor.shape[0] == integration_prediction.shape[0]
            print('current epoch: %s, predict %s points' % (global_step, i))

            integration_data_target_tensor_i = data_target_tensor[:, :, -1, i]
            #speed_data_target_tensor_i = data_target_tensor[:, :, -1, i]

            integration_prediction_i = integration_prediction[:, :, i]
            #speed_prediction_i = speed_prediction[:, :, i]

            # flow
            integration_mae = mean_absolute_error(integration_data_target_tensor_i, integration_prediction_i)
            integration_rmse = mean_squared_error(integration_data_target_tensor_i, integration_prediction_i) ** 0.5
            integration_mape = masked_mape_np(integration_data_target_tensor_i, integration_prediction_i, 0)
            # rmse = mean_squared_error(data_target_tensor[:, :, 0, i], prediction[:, :, i]) ** 0.5
            # mape = masked_mape_np(data_target_tensor[:, :, 0, i], prediction[:, :, i], 0)
            '''
            # speed
            speed_mae = mean_absolute_error(speed_data_target_tensor_i, speed_prediction_i)
            speed_rmse = mean_squared_error(speed_data_target_tensor_i, speed_prediction_i) ** 0.5
            speed_mape = masked_mape_np(speed_data_target_tensor_i, speed_prediction_i, 0)
            '''

            print('integration_MAE: %.2f' % (integration_mae))
            print('integration_RMSE: %.2f' % (integration_rmse))
            print('integration_MAPE: %.2f' % (integration_mape))
            #print('speed_MAE: %.2f' % (speed_mae))
            #print('speed_RMSE: %.2f' % (speed_rmse))
            #print('speed_MAPE: %.2f' % (speed_mape))

            integration_excel_list.extend([integration_mae, integration_rmse, integration_mape])
            # speed_excel_list.extend([speed_mae, speed_rmse, speed_mape])

        # print overall results----flow
        integration_mae = mean_absolute_error(data_target_tensor[:, :, -1, :].reshape(-1, 1), integration_prediction.reshape(-1, 1))
        integration_rmse = mean_squared_error(data_target_tensor[:, :, -1, :].reshape(-1, 1), integration_prediction.reshape(-1, 1)) ** 0.5
        integration_mape = masked_mape_np(data_target_tensor[:, :, -1, :].reshape(-1, 1), integration_prediction.reshape(-1, 1), 0)
        '''
        # print overall results----speed
        speed_mae = mean_absolute_error(data_target_tensor[:, :, -1, :].reshape(-1, 1), speed_prediction.reshape(-1, 1))
        speed_rmse = mean_squared_error(data_target_tensor[:, :, -1, :].reshape(-1, 1), speed_prediction.reshape(-1, 1)) ** 0.5
        speed_mape = masked_mape_np(data_target_tensor[:, :, -1, :].reshape(-1, 1), speed_prediction.reshape(-1, 1), 0)
        '''

        print('================================')
        print('integration all MAE: %.2f' % (integration_mae))
        print('integration all RMSE: %.2f' % (integration_rmse))
        print('integration all MAPE: %.2f' % (integration_mape))
        #print('speed all MAE: %.2f' % (speed_mae))
        #print('speed all RMSE: %.2f' % (speed_rmse))
        #print('speed all MAPE: %.2f' % (speed_mape))
        integration_excel_list.extend([integration_mae, integration_rmse, integration_mape])
        #speed_excel_list.extend([speed_mae, speed_rmse, speed_mape])


        print('integration_excel_list', integration_excel_list)
        #print('speed_excel_list', speed_excel_list)


def predict_main(params_filename, global_step, data_loader, data_target_tensor, _mean, _std, type):
    '''

    :param global_step: int
    :param data_loader: torch.utils.data.utils.DataLoader
    :param data_target_tensor: tensor
    :param mean: (1, 1, 3, 1)
    :param std: (1, 1, 3, 1)
    :param type: string
    :return:
    '''

    params_filename = os.path.join(params_path, 'epoch_%s.params' % global_step)
    print('load weight from:', params_filename)

    net.load_state_dict(torch.load(params_filename))

    predict_and_save_results_my(net, data_loader, data_target_tensor, global_step, _mean, _std, params_path, type)


if __name__ == '__main__':
    # Best Epoch during Training
    best_epoch = 0

    # Same Setting as train_my.py

    # params_path = 'Experiment/PEMS04_embed_size64_2loss'  # Path for saving network parameters
    # print('params_path:', params_path)
    # filename = 'PEMS04/pems04_r1_d0_w0_2loss_astcgn.npz'  # Data generated by prepareData.py
    # filename = 'PEMS04/pems04_r1_d0_w0_2loss_crossattention_1.npz'  # Data generated by prepareData.py
    # adj_filename = './PEMS04/distance.csv'  # path for adjacency_matrix

    params_path = 'LOS-STTN-main/Experiment/PEMS08_embed_size64_2loss'  # Path for saving network parameters
    print('params_path:', params_path)
    filename = 'LOS-STTN-main/PEMS08/pems08_r1_d0_w0_2loss_crossattention_1.npz'
    # filename = 'PEMS08/pems08_r1_d0_w0_2loss_astcgn_1.npz'  # Data generated by prepareData.py
    adj_filename = 'LOS-STTN-main/PEMS08/distance.csv'  # path for adjacency_matrix

    num_of_hours, num_of_days, num_of_weeks = 1, 0, 0  # The same setting as prepareData.py

    # Training Hyparameter
    DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = DEVICE
    batch_size = 32
    learning_rate = 0.01
    epochs = 120
    # num_of_vertices = 307  # pems04
    num_of_vertices = 170  # pems08

    # Generate Data Loader
    train_loader, train_target_tensor, val_loader, val_target_tensor, test_loader, test_target_tensor, _mean, _std = load_graphdata_channel_my(
        filename, num_of_hours, num_of_days, num_of_weeks, DEVICE, batch_size)

    ### Adjacency Matrix Import
    # 邻接矩阵
    adj_mx, distance_mx = get_adjacency_matrix(adj_filename, num_of_vertices, id_filename=None)
    # adj_mx = pd.read_csv('./PEMSD7/W_25.csv', header = None)
    # adj_mx = import_pkl('/home/wzhangcd@HKUST/Commonpkg/adj_mx_tran_89.pkl')
    # adj_mx = np.array(adj_mx)
    A = adj_mx
    A = torch.Tensor(A)

    ### Training Hyparameter
    in_channels = 1  # Channels of input
    embed_size = 256  # Dimension of hidden embedding features
    time_num = 288
    num_layers = 3  # Number of ST Block
    T_dim = 12  # Input length, should be the same as prepareData.py
    output_T_dim = 12  # Output Expected length
    heads = 8  # Number of Heads in MultiHeadAttention
    cheb_K = 3  # Order for Chebyshev Polynomials (Eq 2)
    forward_expansion = 4  # Dimension of Feed Forward Network: embed_size --> embed_size * forward_expansion --> embed_size
    dropout = 0

    # Construct Network
    # 用线性层进行 positional embedding 的 sttn
    # net = STTransformer(
    #     A,
    #     in_channels,
    #     embed_size,
    #     time_num,
    #     num_layers,
    #     T_dim,
    #     output_T_dim,
    #     heads,
    #     cheb_K,
    #     forward_expansion,
    #     dropout)

    # 用三角函数方法去进行 positional embedding 的 sttn
    # net = STTransformer_sinembedding(
    #     A,
    #     in_channels,
    #     embed_size,
    #     time_num,
    #     num_layers,
    #     T_dim,
    #     output_T_dim,
    #     heads,
    #     cheb_K,
    #     forward_expansion, dropout)

    # flow_speed 在末尾连接的 sttn
    # net = FinalModel_sinembedding(
    #     A,
    #     in_channels,
    #     embed_size,
    #     time_num,
    #     num_layers,
    #     T_dim,
    #     output_T_dim,
    #     heads,
    #     cheb_K,
    #     forward_expansion,
    #     num_of_vertices,
    #     dropout=0)

    # 带 flow_speed cross-attention 模块的 sttn
    net = FS_ST_Transformer(
        A,
        in_channels,
        embed_size,
        time_num,
        num_layers,
        T_dim,
        output_T_dim,
        heads,
        cheb_K,
        forward_expansion,
        num_of_vertices,
        dropout)

    net.to(device)

    predict_main(params_path, best_epoch, test_loader, test_target_tensor, _mean, _std, 'test')
