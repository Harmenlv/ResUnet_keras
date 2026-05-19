

#?encoding:?utf-8

'''
@version:?v1.5
@author:?JiangZongKang
@time:?2019/6/11
@email: jiangzk2018@gmail.com
'''

import os

os.environ["CUDA_VISIBLE_DEVICE"] = "0"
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





    def expend_as(self, tensor, rep):
        return Lambda(lambda x, repnum: K.repeat_elements(x, repnum, axis=3),
			          arguments={'repnum': rep})(tensor)

    def gating_signal(self, input, out_size):

        x = Conv2D(out_size, (1, 1), padding='same')(input)
        x = BatchNormalization()(x)
        x = Activation('relu')(x)
        return x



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





    def unet_ag(self, inputs):

        conv1 = self.double_conv_block(inputs, 64)
        down1 = Conv2D(128, 3, strides=2, padding='same', data_format='channels_last')(conv1)

        conv2 = self.double_conv_block(down1, 128)
        down2 = Conv2D(256, 3, strides=2, padding='same', data_format='channels_last')(conv2)

        conv3 = self.double_conv_block(down2, 256)
        down3 = Conv2D(512, 3, strides=2, padding='same', data_format='channels_last')(conv3)

        conv4 = self.double_conv_block(down3, 512)
        # conv5 = self.fsm(conv4)
        drop = Dropout(0.15)(conv4)

        gating3 = self.gating_signal(drop, 256)
        att3 = self.AttnGatingBlock(conv3, gating3, 256)
        # up3 = Conv2DTranspose(256, (3, 3), strides=(2, 2), padding='same', activation="relu")(drop)
        up3_ = UpSampling2D(size=(2, 2), data_format='channels_last')(drop)
        up3 = Conv2D(256, 3, padding='same', data_format='channels_last')(up3_)
        # up3_bn = BatchNormalization()(up3)
        merge3 = concatenate([up3, att3])
        up_conv3 = self.double_conv_block(merge3, 256)

        gating2 = self.gating_signal(up_conv3, 128)
        att2 = self.AttnGatingBlock(conv2, gating2, 128)
        # up2 = Conv2DTranspose(128, (3, 3), strides=(2, 2), padding='same', activation="relu")(up_conv3)
        up2_ = UpSampling2D(size=(2, 2), data_format='channels_last')(up_conv3)
        up2 = Conv2D(128, 3, padding='same', data_format='channels_last')(up2_)
        # up2_bn = BatchNormalization()(up2)
        merge2 = concatenate([up2, att2])
        up_conv2 = self.double_conv_block(merge2, 128)

        gating1 = self.gating_signal(up_conv2, 64)
        att1 = self.AttnGatingBlock(conv1, gating1, 64)
        # up1 = Conv2DTranspose(64, (3, 3), strides=(2, 2), padding='same', activation="relu")(up_conv2)
        up1_ = UpSampling2D(size=(2, 2), data_format='channels_last')(up_conv2)
        up1 = Conv2D(64, 3, padding='same', data_format='channels_last')(up1_)
        # up1_bn = BatchNormalization()(up1)
        merge1 = concatenate([up1, att1])
        up_conv1 = self.double_conv_block(merge1, 64)

        o = Conv2D(4, 1, padding='same', data_format='channels_last')(up_conv1)
        o = BatchNormalization()(o)
        o = PReLU(shared_axes=[1, 2])(o)
        o = Activation('softmax')(o)

        return o

    def res_unet(self, inputs):
        conv1 = self.res_block_dec(inputs, 64)
        down1 = Conv2D(128, 3, strides=2, padding='same', data_format='channels_last')(conv1)

        conv2 = self.res_block_dec(down1, 128)
        down2 = Conv2D(256, 3, strides=2, padding='same', data_format='channels_last')(conv2)

        conv3 = self.res_block_dec(down2, 256)
        down3 = Conv2D(512, 3, strides=2, padding='same', data_format='channels_last')(conv3)

        conv4 = self.res_block_dec(down3, 512)
        drop4 = Dropout(0.15)(conv4)

        # up3 = Conv2DTranspose(256, (3, 3), strides=(2, 2), padding='same', activation="relu")(drop4)
        up3_ = UpSampling2D(size=(2, 2), data_format='channels_last')(drop4)
        up3 = Conv2D(256, 3, padding='same', data_format='channels_last')(up3_)
        merge3 = concatenate([up3, conv3])
        up_conv3 = self.res_block_enc(merge3, 256)


        # up2 = Conv2DTranspose(128, (3, 3), strides=(2, 2), padding='same', activation="relu")(up_conv3)
        up2_ = UpSampling2D(size=(2, 2), data_format='channels_last')(up_conv3)
        up2 = Conv2D(128, 3, padding='same', data_format='channels_last')(up2_)
        merge2 = concatenate([up2, conv2])
        up_conv2 = self.res_block_enc(merge2, 128)

        # up1 = Conv2DTranspose(64, (3, 3), strides=(2, 2), padding='same', activation="relu")(up_conv2)
        up1_ = UpSampling2D(size=(2, 2), data_format='channels_last')(up_conv2)
        up1 = Conv2D(64, 3, padding='same', data_format='channels_last')(up1_)
        merge1 = concatenate([up1, conv1])
        up_conv1 = self.res_block_enc(merge1, 64)

        o = BatchNormalization()(up_conv1)
        o = PReLU(shared_axes=[1, 2])(o)
        o = Conv2D(4, 1, padding='same', data_format='channels_last')(o)
        o = Activation('softmax')(o)

        return o












