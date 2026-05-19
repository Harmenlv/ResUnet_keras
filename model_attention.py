# ?encoding:?utf-8
import os

os.environ["CUDA_VISIBLE_DEVICE"] = "0"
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
from keras.utils import plot_model, multi_gpu_model
from attention_block import *
from losses import *

from keras.backend import mean, squeeze, expand_dims

import tensorflow as tf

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

        out = self.unet(inputs=i_)
        model = Model(i, out)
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

    def rotate_attention(self, x, out_dim):

        def mul1(x):
            return tf.transpose(x, (0, 3, 2, 1))

        def mul2(x):
            return tf.transpose(x, (0, 1, 3, 2))

        def max_tensor(x, axis):
            return tf.keras.backend.max(x,axis,True)

        def mean_tensor(x, axis):
            return mean(x,axis,True)


        # x = PReLU(shared_axes=[1, 2])(x)
        # y1 = mean(x,3,True)
        y1 = Lambda(mul1)(x)
        y1_ = Lambda(mean_tensor, arguments={'axis': 3})(y1)
        y1__ = Lambda(max_tensor, arguments={'axis': 3})(y1)
        Y1 = concatenate([y1_, y1__])
        Y1 = Conv2D(1, 7, padding='same', data_format='channels_last')(Y1)
        Y1 = BatchNormalization()(Y1)
        Y1 = Activation('sigmoid')(Y1)
        Y1 = multiply([Y1, y1])
        Y1 = BatchNormalization()(Y1)
        Y1 = Activation('relu')(Y1)
        Y1 = Lambda(mul1)(Y1)


        y2 = Lambda(mul2)(x)
        # y2 = tf.transpose(x,(0,3,2,1))
        y2_ = Lambda(mean_tensor, arguments={'axis': 3})(y2)
        y2__ = Lambda(max_tensor, arguments={'axis': 3})(y2)
        Y2 = concatenate([y2_, y2__])
        Y2 = Conv2D(1, 7, padding='same', data_format='channels_last')(Y2)
        Y2 = BatchNormalization()(Y2)
        Y2 = Activation('sigmoid')(Y2)
        Y2 = multiply([Y2, y2])
        Y2 = BatchNormalization()(Y2)
        Y2 = Activation('relu')(Y2)

        # Y2 = tf.transpose(Y2,(0,3,2,1))
        Y2 = Lambda(mul2)(Y2)

        # y3 = tf.transpose(x,(0,3,2,1))

        y3_ = Lambda(mean_tensor, arguments={'axis': 3})(x)
        # y3_ = mean(y3, 3, True)
        y3__ = Lambda(max_tensor, arguments={'axis': 3})(x)
        # y3__ = tf.keras.backend.max(y3, 3, True)
        Y3 = concatenate([y3_, y3__])
        Y3 = Conv2D(1, 7, padding='same', data_format='channels_last')(Y3)
        Y3 = BatchNormalization()(Y3)
        Y3 = Activation('sigmoid')(Y3)
        Y3 = multiply([Y3, x])
        Y3 = BatchNormalization()(Y3)
        Y3 = Activation('relu')(Y3)



        y4 = concatenate([Y1,Y2])
        y4 = BatchNormalization()(y4)
        y4 = Activation('relu')(y4)

        y4 = concatenate([y4, Y3])
        y4 = BatchNormalization()(y4)
        y4 = Activation('relu')(y4)



        y4 = Conv2D(out_dim, 1, padding='same', data_format='channels_last')(y4)

        y4 = BatchNormalization()(y4)
        y4 = Activation('relu')(y4)

        return y4

    def unet(self, inputs):
        conv1 = Conv2D(64, 3, activation='relu', padding='same', data_format='channels_last')(inputs)
        down1 = Conv2D(64, 3, activation='relu', padding='same', data_format='channels_last')(conv1)
        pool1 = MaxPooling2D(pool_size=(2, 2), strides=(2, 2), padding='same')(down1)

        conv2 = Conv2D(128, 3, activation='relu', padding='same', data_format='channels_last')(pool1)
        down2 = Conv2D(128, 3, activation='relu', padding='same', data_format='channels_last')(conv2)
        pool2 = MaxPooling2D(pool_size=(2, 2), strides=(2, 2), padding='same')(down2)

        conv3 = Conv2D(256, 3, activation='relu', padding='same', data_format='channels_last')(pool2)
        down3 = Conv2D(256, 3, activation='relu', padding='same', data_format='channels_last')(conv3)
        pool3 = MaxPooling2D(pool_size=(2, 2), strides=(2, 2), padding='same')(down3)

        conv4 = Conv2D(512, 3, activation='relu', padding='same', data_format='channels_last')(pool3)

        drop4 = Dropout(0.15)(conv4)

        up3_ = UpSampling2D(size=(2, 2), data_format='channels_last')(drop4)
        up3 = Conv2D(256, 3, activation='relu', padding='same', data_format='channels_last')(up3_)

        merge3 = self.rotate_attention(conv3, 256)
        merge3 = concatenate([merge3, up3])

        up_conv3 = Conv2D(256, 3, activation='relu', padding='same', data_format='channels_last')(merge3)

        up2_ = UpSampling2D(size=(2, 2), data_format='channels_last')(up_conv3)
        up2 = Conv2D(128, 3, activation='relu', padding='same', data_format='channels_last')(up2_)

        merge2 = self.rotate_attention(conv2, 128)
        merge2 = concatenate([merge2, up2])
        up_conv2 = Conv2D(256, 3, activation='relu', padding='same', data_format='channels_last')(merge2)

        up1_ = UpSampling2D(size=(2, 2), data_format='channels_last')(up_conv2)
        up1 = Conv2D(64, 3, activation='relu', padding='same', data_format='channels_last')(up1_)

        merge1 = self.rotate_attention(conv1, 64)
        merge1 = concatenate([merge1, up1])
        up_conv1 = Conv2D(256, 3, activation='relu', padding='same', data_format='channels_last')(merge1)

        o = BatchNormalization()(up_conv1)
        o = PReLU(shared_axes=[1, 2])(o)
        o = Conv2D(4, 1, padding='same', data_format='channels_last')(o)
        o = Activation('softmax')(o)

        return o