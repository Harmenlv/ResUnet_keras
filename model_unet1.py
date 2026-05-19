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
import tensorflow as tf
from keras.utils import plot_model, multi_gpu_model

from losses import *

from keras.backend import mean, squeeze, expand_dims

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

    def unet(self, inputs):
        conv1 = Conv2D(64, 3, activation='relu', padding='same', data_format='channels_last')(inputs)
        conv1 = Conv2D(64, 3, activation='relu', padding='same', data_format='channels_last')(conv1)
        pool1 = MaxPooling2D(pool_size=(2, 2), strides=(2, 2), padding='same')(conv1)

        conv2 = Conv2D(128, 3, activation='relu', padding='same', data_format='channels_last')(pool1)
        conv2 = Conv2D(128, 3, activation='relu', padding='same', data_format='channels_last')(conv2)
        pool2 = MaxPooling2D(pool_size=(2, 2), strides=(2, 2), padding='same')(conv2)

        conv3 = Conv2D(256, 3, activation='relu', padding='same', data_format='channels_last')(pool2)
        conv3 = Conv2D(256, 3, activation='relu', padding='same', data_format='channels_last')(conv3)
        pool3 = MaxPooling2D(pool_size=(2, 2), strides=(2, 2), padding='same')(conv3)

        conv4 = Conv2D(512, 3, activation='relu', padding='same', data_format='channels_last')(pool3)
        conv4 = Conv2D(512, 3, activation='relu', padding='same', data_format='channels_last')(conv4)
        drop4 = Dropout(0.5)(conv4)
        pool4 = MaxPooling2D(pool_size=(2, 2), strides=(2, 2), padding='same')(drop4)

        conv5 = Conv2D(1024, 3, activation='relu', padding='same', data_format='channels_last')(pool4)
        conv5 = Conv2D(1024, 3, activation='relu', padding='same', data_format='channels_last')(conv5)
        drop5 = Dropout(0.5)(conv5)

        up6 = Conv2D(512, 2, activation='relu', padding='same', data_format='channels_last')(
            UpSampling2D(size=(2, 2), data_format='channels_last')(drop5))
        merge6 = concatenate([drop4, up6])
        conv6 = Conv2D(512, 3, activation='relu', padding='same', data_format='channels_last')(merge6)
        conv6 = Conv2D(512, 3, activation='relu', padding='same', data_format='channels_last')(conv6)

        up7 = Conv2D(256, 2, activation='relu', padding='same', data_format='channels_last')(UpSampling2D(size=(2, 2), data_format='channels_last')(conv6))
        merge7 = concatenate([conv3, up7])
        conv7 = Conv2D(256, 3, activation='relu', padding='same', data_format='channels_last')(merge7)
        conv7 = Conv2D(256, 3, activation='relu', padding='same', data_format='channels_last')(conv7)

        up8 = Conv2D(128, 2, activation='relu', padding='same', data_format='channels_last')(
            UpSampling2D(size=(2, 2), data_format='channels_last')(conv7))
        merge8 = concatenate([conv2, up8])
        conv8 = Conv2D(128, 3, activation='relu', padding='same', data_format='channels_last')(merge8)
        conv8 = Conv2D(128, 3, activation='relu', padding='same', data_format='channels_last')(conv8)

        up9 = Conv2D(64, 2, activation='relu', padding='same', data_format='channels_last')(
            UpSampling2D(size=(2, 2), data_format='channels_last')(conv8))
        merge9 = concatenate([conv1, up9])
        conv9 = Conv2D(64, 3, activation='relu', padding='same', data_format='channels_last')(merge9)
        conv9 = Conv2D(64, 3, activation='relu', padding='same', data_format='channels_last')(conv9)
        conv9 = Conv2D(2, 3, activation='relu', padding='same', data_format='channels_last')(conv9)

        o = BatchNormalization()(conv9)
        o = PReLU(shared_axes=[1, 2])(o)
        o = Conv2D(4, 1, padding='same', data_format='channels_last')(o)
        o = Activation('softmax')(o)

        return o

















