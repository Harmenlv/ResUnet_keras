import os

os.environ["CUDA_VISIBLE_DEVICE"] = "1"
import numpy as np
import keras.backend as K
from keras import layers
from keras.models import Model, load_model
from keras.layers.advanced_activations import PReLU
from keras.layers.convolutional import Conv2D, MaxPooling2D,DepthwiseConv2D
from keras.layers.normalization import BatchNormalization
from keras.layers import ReLU, dot, Dropout, GaussianNoise, Input, Activation, Reshape, Lambda, multiply, Conv2DTranspose, UpSampling2D, concatenate, add, Dense, GlobalMaxPooling2D, GlobalAveragePooling2D, SeparableConv2D, Multiply, Concatenate, Permute
from keras.optimizers import SGD
from keras.regularizers import l2
import tensorflow as tf
from keras.utils import plot_model, multi_gpu_model

from losses import *


class GAU(object):
    def __init__(self, channels_high, channels_low, upsample=True):
        super(GAU, self).__init__()
        # Global Attention Upsample
        self.upsample = upsample

        self.conv3x3 =Conv2D(int(channels_low.shape[3]), kernel_size=3, padding='same', use_bias=False)(channels_low)
        self.bn_low = BatchNormalization(axis=-1, momentum=0.99, epsilon=0.001)(channels_low)

        self.conv1x1 = Conv2D(int(channels_low.shape[3]), kernel_size=1, padding='same', use_bias=False)(channels_high)
        self.bn_high = BatchNormalization(axis=-1, momentum=0.99, epsilon=0.001)(channels_high)

        if upsample:
            self.conv_upsample = Conv2DTranspose(int(channels_high.shape[3]), kernel_size=4, strides=2, padding='same', use_bias=False)(channels_high)
            self.bn_upsample = BatchNormalization(axis=-1, momentum=0.99, epsilon=0.001)(channels_high)
        else:
            self.conv_reduction = Conv2D(int(channels_high.shape[3]), kernel_size=1, padding='same', use_bias=False)(channels_low)
            self.bn_reduction = BatchNormalization(axis=-1, momentum=0.99, epsilon=0.001)(channels_low)
        self.relu =Activation('relu')

    def forward(self, fms_high, fms_low, fm_mask=None):

        b, c, h, w = fms_high.shape

        fms_high_gp = GlobalAveragePooling2D()(fms_high)
        fms_high_gp = Reshape((1, 1, int(fms_high.shape[3])))(fms_high_gp)
        fms_high_gp = self.conv1x1(fms_high_gp)
        fms_high_gp = self.bn_high(fms_high_gp)
        fms_high_gp = self.relu()(fms_high_gp)

        # fms_low_mask = torch.cat([fms_low, fm_mask], dim=1)
        fms_low_mask = self.conv3x3(fms_low)
        fms_low_mask = self.bn_low(fms_low_mask)
        fms_low_mask = self.relu()(fms_low_mask)
        fms_att = multiply([fms_low_mask, fms_high_gp])


        if self.upsample:
            out = self.relu(
                    )(concatenate([fms_high, fms_att]))
        else:
            out = self.relu(
                    )(concatenate([fms_high, fms_att]))

        return out
