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
    Multiply, Concatenate, Permute, RepeatVector,AveragePooling2D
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

    def expend_as(self, tensor):
        return Lambda(lambda x: tf.transpose(tensor,(0,3,2,1)))(tensor)



    def rotate_attention(self, x, out_dim):

        def mul(x):
            return tf.transpose(x, (0, 3, 2, 1))

        def max_tensor(x, axis):
            return tf.keras.backend.max(x,axis,True);

        def mean_tensor(x, axis):
            return mean(x,axis,True);


        # y1 = mean(x,3,True)
        y1 = Lambda(mean_tensor, arguments={'axis': 3})(x)
        # y1_ = tf.keras.backend.max(x,3,True)
        y1_ = Lambda(max_tensor, arguments={'axis': 3})(x)
        Y1 = concatenate([y1,y1_ ])
        Y1 = Conv2D(1, 7, padding='same', data_format='channels_last')(Y1)
        Y1 = BatchNormalization()(Y1)
        Y1 = Activation('sigmoid')(Y1)
        Y1 = multiply([Y1, x])

        y2 = Lambda(mul)(x)
        # y2 = tf.transpose(x,(0,3,2,1))
        y2_ = Lambda(mean_tensor, arguments={'axis': 3})(y2)
        # y2_ = mean(y2, 3, True)
        y2__ = Lambda(max_tensor, arguments={'axis': 3})(y2)
        # y2__ = tf.keras.backend.max(y2, 3, True)
        Y2 = concatenate([y2_, y2__])
        Y2 = Conv2D(1, 7, padding='same', data_format='channels_last')(Y2)
        Y2 = BatchNormalization()(Y2)
        Y2 = Activation('sigmoid')(Y2)
        Y2 = multiply([Y2, y2])

        # Y2 = tf.transpose(Y2,(0,3,2,1))
        Y2 = Lambda(mul)(Y2)

        # y3 = tf.transpose(x,(0,3,2,1))
        y3 = Lambda(mul)(x)
        y3_ = Lambda(mean_tensor, arguments={'axis': 3})(y3)
        # y3_ = mean(y3, 3, True)
        y3__ = Lambda(max_tensor, arguments={'axis': 3})(y3)
        # y3__ = tf.keras.backend.max(y3, 3, True)
        Y3 = concatenate([y3_, y3__])
        Y3 = Conv2D(1, 7, padding='same', data_format='channels_last')(Y3)
        Y3 = BatchNormalization()(Y3)
        Y3 = Activation('sigmoid')(Y3)
        Y3 = multiply([Y3, y3])

        Y3 = Lambda(mul)(Y3)
        # Y3 = tf.transpose(Y3,(0,3,2,1))

        y4 = concatenate([Y1,Y2])
        y4 = BatchNormalization()(y4)
        y4 = Activation('sigmoid')(y4)

        y4 = concatenate([y4, Y3])
        y4 = BatchNormalization()(y4)
        y4 = Activation('sigmoid')(y4)

        y4 = Conv2D(out_dim, 1, padding='same', data_format='channels_last')(y4)

        y4 = BatchNormalization()(y4)
        y4 = Activation('sigmoid')(y4)

        return y4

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

        merge3 = self.rotate_attention(conv3, 256)
        merge3 = concatenate([merge3, up3])
        up_conv3 = self.res_block_enc(merge3, 256)

        # up2 = Conv2DTranspose(128, (3, 3), strides=(2, 2), padding='same', activation="relu")(up_conv3)
        up2_ = UpSampling2D(size=(2, 2), data_format='channels_last')(up_conv3)
        up2 = Conv2D(128, 3, padding='same', data_format='channels_last')(up2_)

        merge2 = self.rotate_attention(conv2, 128)
        merge2 = concatenate([merge2, up2])
        up_conv2 = self.res_block_enc(merge2, 128)

        # up1 = Conv2DTranspose(64, (3, 3), strides=(2, 2), padding='same', activation="relu")(up_conv2)
        up1_ = UpSampling2D(size=(2, 2), data_format='channels_last')(up_conv2)
        up1 = Conv2D(64, 3, padding='same', data_format='channels_last')(up1_)

        merge1 = self.rotate_attention(conv1, 64)
        merge1 = concatenate([merge1, up1])
        up_conv1 = self.res_block_enc(merge1, 64)

        o = BatchNormalization()(up_conv1)
        o = PReLU(shared_axes=[1, 2])(o)
        o = Conv2D(4, 1, padding='same', data_format='channels_last')(o)
        o = Activation('softmax')(o)

        return o
































