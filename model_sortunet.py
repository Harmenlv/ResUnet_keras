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

    # def soca(self, x, out_dim):
    #     out_dam = out_dim / 2
    #     y1 = Conv2D(int(out_dam), 3, padding='same', data_format='channels_last')(x)
    #     y1 = BatchNormalization()(y1)
    #     y1 = Activation('relu')(y1)
    #
    #     y2 = Conv2D(int(out_dam), 3, padding='same', data_format='channels_last')(x)
    #     y2 = BatchNormalization()(y2)
    #     y2 = Activation('relu')(y2)
    #
    #     soca = multiply([y1, y2])
    #     soca = BatchNormalization()(soca)
    #     soca = Activation('relu')(soca)
    #
    #     soca = Conv2D(int(out_dam), 3, padding='same', data_format='channels_last')(soca)
    #     soca = BatchNormalization()(soca)
    #     soca = Activation('relu')(soca)
    #
    #     scale2 = add([soca, y1])
    #     scale2 = BatchNormalization()(scale2)
    #     scale2 = Activation('relu')(scale2)
    #
    #     scale2 = add([scale2, y2])
    #     scale2 = BatchNormalization()(scale2)
    #     scale2 = Activation('relu')(scale2)
    #
    #     scale2 = Conv2D(int(out_dim), 1, padding='same', data_format='channels_last')(scale2)
    #     scale2 = BatchNormalization()(scale2)
    #     scale2 = Activation('relu')(scale2)
    #     scale2 = add([scale2, x])
        # scale2 = add([soca, y1])
        # scale2 = BatchNormalization()(scale2)
        # scale2 = Activation('relu')(scale2)
        #
        # scale2 = add([scale2, y2])
        # scale2 = BatchNormalization()(scale2)
        # scale2 = Activation('relu')(scale2)
        #
        # y3 = Conv2D(int(out_dim), 1, padding='same', data_format='channels_last')(scale2)
        # y3 = BatchNormalization()(y3)
        # y3 = Activation('relu')(y3)
        # scale3 = add([y3, x])

        return scale2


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

        soca = multiply([up3, conv3])
        soca = BatchNormalization()(soca)
        soca = Activation('relu')(soca)
        soca = Conv2D(256, 3, padding='same', data_format='channels_last')(soca)
        soca = BatchNormalization()(soca)
        soca = Activation('relu')(soca)
        merge3 = add([soca, up3])
        merge3 = BatchNormalization()(merge3)
        merge3 = Activation('relu')(merge3)

        merge3 = add([merge3, conv3])
        merge3 = BatchNormalization()(merge3)
        merge3 = Activation('relu')(merge3)

        up_conv3 = Conv2D(256, 3, activation='relu', padding='same', data_format='channels_last')(merge3)

        up2_ = UpSampling2D(size=(2, 2), data_format='channels_last')(up_conv3)
        up2 = Conv2D(128, 3, activation='relu', padding='same', data_format='channels_last')(up2_)

        soca1 = multiply([up2, conv2])
        soca1 = BatchNormalization()(soca1)
        soca1 = Activation('relu')(soca1)
        soca1 = Conv2D(128, 3, padding='same', data_format='channels_last')(soca1)
        soca1 = BatchNormalization()(soca1)
        soca1 = Activation('relu')(soca1)

        merge2 = add([soca1, up2])
        merge2 = BatchNormalization()(merge2)
        merge2 = Activation('relu')(merge2)

        merge2 = add([merge2, conv2])
        merge2 = BatchNormalization()(merge2)
        merge2 = Activation('relu')(merge2)

        up_conv2 = Conv2D(256, 3, activation='relu', padding='same', data_format='channels_last')(merge2)

        up1_ = UpSampling2D(size=(2, 2), data_format='channels_last')(up_conv2)
        up1 = Conv2D(64, 3, activation='relu', padding='same', data_format='channels_last')(up1_)

        merge1 = concatenate([up1, conv1])
        up_conv1 = Conv2D(256, 3, activation='relu', padding='same', data_format='channels_last')(merge1)

        o = BatchNormalization()(up_conv1)
        o = PReLU(shared_axes=[1, 2])(o)
        o = Conv2D(4, 1, padding='same', data_format='channels_last')(o)
        o = Activation('softmax')(o)

        return o