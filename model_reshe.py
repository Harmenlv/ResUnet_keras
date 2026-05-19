# ?encoding:?utf-8

'''
@version:?v1.5
@author:?JiangZongKang
@time:?2019/6/11
@email: jiangzk2018@gmail.com
'''

import os

os.environ["CUDA_VISIBLE_DEVICE"] = "1"
import numpy as np
import keras.backend as K
from keras import layers
from keras.models import Model, load_model
from keras.layers.advanced_activations import PReLU
from keras.layers.convolutional import Conv2D, MaxPooling2D, DepthwiseConv2D
from keras.layers.normalization import BatchNormalization
from keras.layers import ReLU, dot, Dropout, GaussianNoise, Input, Activation, Reshape, Lambda, multiply, \
    Conv2DTranspose, UpSampling2D, concatenate, add, Dense, GlobalMaxPooling2D, GlobalAveragePooling2D, SeparableConv2D, \
    Multiply, Concatenate, Permute, RepeatVector
from keras.optimizers import SGD
from keras.regularizers import l2
import tensorflow as tf
from keras.utils import plot_model, multi_gpu_model

from losses import *

from tensorflow.keras.backend import mean, squeeze, expand_dims

K.set_image_data_format("channels_last")


class Unet_model(object):

    def __init__(self, img_shape, load_model_weights=None):
        self.img_shape = img_shape
        self.load_model_weights = load_model_weights
        self.model = self.compile_unet()

    def compile_unet(self):
        """
        compile the U-net model
        """
        i = Input(shape=self.img_shape)
        # add gaussian noise to the first layer to combat overfitting
        i_ = GaussianNoise(0.01)(i)

        #  order change  bn prelu conv
        # i_ = Conv2D(32, 3, padding='same', data_format='channels_last')(i_)
        i_ = BatchNormalization()(i_)
        i_ = PReLU(shared_axes=[1, 2])(i_)
        i_ = Conv2D(64, 3, padding='same', data_format='channels_last')(i_)

        out = self.res_unet(inputs=i_)
        model = Model(input=i, output=out)
        # parallel_model = multi_gpu_model(model, gpus=2)
        #
        sgd = SGD(lr=0.085, momentum=0.95, decay=5e-6, nesterov=True)
        # sgd = SGD(lr=0.07, momentum=0.75, decay=5e-6, nesterov=False)

        #
        model.compile(
            loss=gen_dice_loss,
            optimizer=sgd,
            metrics=[
                dice_whole_metric,
                dice_core_metric,
                dice_en_metric])

        # load weights if set for prediction
        if self.load_model_weights is not None:
            model.load_weights(self.load_model_weights)
            # parallel_model.load_weights(self.load_model_weights)

        return model
        # return parallel_model

    def soca(self, x, out_dim):
        y1 = Conv2D(int(out_dim * 16), 1, padding='same', data_format='channels_last')(x)
        y1 = BatchNormalization()(y1)
        y1 = Activation('relu')(y1)

        y2 = Conv2D((out_dim * 16), 1, padding='same', data_format='channels_last')(x)
        y2 = BatchNormalization()(y2)
        y2 = Activation('relu')(y2)

        soca = multiply([y1, y2])
        soca = BatchNormalization()(soca)
        soca = Activation('relu')(soca)

        soca = Conv2D(int(out_dim), 1, padding='same', data_format='channels_last')(soca)
        soca = BatchNormalization()(soca)
        soca = Activation('relu')(soca)

        scale2 = add([soca, x])

        return scale2

    def res_block_dec(self, x, dim, format_="channels_last"):
        n = BatchNormalization()(x)
        n = PReLU(shared_axes=[1, 2])(n)

        n = Conv2D(dim, 3, padding='same', data_format=format_)(n)
        # r = Conv2D(dim, 3, padding='same', data_format=format_)(n)

        # n = BatchNormalization()(r)
        # n = BatchNormalization()(n)
        # n = PReLU(shared_axes=[1, 2])(n)
        # n = Conv2D(dim, 3, padding='same', data_format=format_)(n)

        n = BatchNormalization()(n)
        n = PReLU(shared_axes=[1, 2])(n)
        n = Conv2D(dim, 3, padding='same', data_format=format_)(n)
        # shortcut = Conv2D(dim, 1, padding='same', data_format=format_, use_bias=False)(x)
        n = add([x, n])
        # n = add([r, n])

        return n

    def res_block_enc(self, x, dim, format_="channels_last"):
        n = BatchNormalization()(x)
        n = PReLU(shared_axes=[1, 2])(n)
        n = Conv2D(dim, 3, padding='same', data_format=format_)(n)

        n = BatchNormalization()(n)
        n = PReLU(shared_axes=[1, 2])(n)
        n = Conv2D(dim, 3, padding='same', data_format=format_)(n)

        shortcut = Conv2D(dim, 1, padding='same', data_format=format_, use_bias=False)(x)
        n = add([shortcut, n])

        return n

    def res_block_dec1(self, x, dim, format_="channels_last"):
        n = BatchNormalization()(x)
        n = PReLU(shared_axes=[1, 2])(n)
        n1 = Conv2D(dim * 2, 3, padding='same', data_format=format_)(n)
        n1 = BatchNormalization()(n1)
        n1 = PReLU(shared_axes=[1, 2])(n1)
        n2 = Conv2D(dim * 2, 3, padding='same', data_format=format_)(n)
        n2 = BatchNormalization()(n2)
        n2 = PReLU(shared_axes=[1, 2])(n2)

        n = multiply([n1, n2])
        n = Conv2D(dim, 1, padding='same', data_format=format_)(n)
        n = BatchNormalization()(n)
        n = PReLU(shared_axes=[1, 2])(n)

        n3 = add([n1, n2])
        n3 = Conv2D(dim, 1, padding='same', data_format=format_)(n3)
        n3 = BatchNormalization()(n3)
        n3 = PReLU(shared_axes=[1, 2])(n3)

        n = add([n3, n])

        return n

    def res_block_enc1(self, x, dim, format_="channels_last"):
        n = BatchNormalization()(x)
        n = PReLU(shared_axes=[1, 2])(n)
        n1 = Conv2D(dim * 2, 3, padding='same', data_format=format_)(n)
        n1 = BatchNormalization()(n1)
        n1 = PReLU(shared_axes=[1, 2])(n1)
        n2 = Conv2D(dim * 2, 3, padding='same', data_format=format_)(n)
        n2 = BatchNormalization()(n2)
        n2 = PReLU(shared_axes=[1, 2])(n2)

        # shortcut = Conv2D(dim, 1, padding='same', data_format=format_, use_bias=False)(x)

        n = multiply([n1, n2])
        n = Conv2D(dim, 1, padding='same', data_format=format_)(n)
        n = BatchNormalization()(n)
        n = PReLU(shared_axes=[1, 2])(n)

        n3 = add([n1, n2])
        n3 = Conv2D(dim, 1, padding='same', data_format=format_)(n3)
        n3 = BatchNormalization()(n3)
        n3 = PReLU(shared_axes=[1, 2])(n3)

        n = add([n3, n])

        return n

    def res_unet(self, inputs):
        conv1 = self.res_block_dec(inputs, 64)
        down1 = Conv2D(128, 3, strides=2, padding='same', data_format='channels_last')(conv1)

        conv2 = self.res_block_dec(down1, 128)
        down2 = Conv2D(256, 3, strides=2, padding='same', data_format='channels_last')(conv2)

        conv3 = self.res_block_dec1(down2, 256)
        down3 = Conv2D(512, 3, strides=2, padding='same', data_format='channels_last')(conv3)

        conv4 = self.res_block_dec(down3, 512)
        drop4 = Dropout(0.15)(conv4)

        # up3 = Conv2DTranspose(256, (3, 3), strides=(2, 2), padding='same', activation="relu")(drop4)
        up3_ = UpSampling2D(size=(2, 2), data_format='channels_last')(drop4)
        up3 = Conv2D(256, 3, padding='same', data_format='channels_last')(up3_)

        merge3 = self.soca(conv3, 256)
        merge3 = concatenate([merge3, up3])
        up_conv3 = self.res_block_enc(merge3, 256)

        # up2 = Conv2DTranspose(128, (3, 3), strides=(2, 2), padding='same', activation="relu")(up_conv3)
        up2_ = UpSampling2D(size=(2, 2), data_format='channels_last')(up_conv3)
        up2 = Conv2D(128, 3, padding='same', data_format='channels_last')(up2_)

        merge2 = self.soca(conv2, 128)
        merge2 = concatenate([merge2, up2])
        up_conv2 = self.res_block_enc(merge2, 128)

        # up1 = Conv2DTranspose(64, (3, 3), strides=(2, 2), padding='same', activation="relu")(up_conv2)
        up1_ = UpSampling2D(size=(2, 2), data_format='channels_last')(up_conv2)
        up1 = Conv2D(64, 3, padding='same', data_format='channels_last')(up1_)

        merge1 = self.soca(conv1, 64)
        merge1 = concatenate([merge1, up1])

        up_conv1 = self.res_block_enc(merge1, 64)

        o = BatchNormalization()(up_conv1)
        o = PReLU(shared_axes=[1, 2])(o)
        o = Conv2D(4, 1, padding='same', data_format='channels_last')(o)
        o = Activation('softmax')(o)

        return o









































































