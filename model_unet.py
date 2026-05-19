#?encoding:?utf-8
import os


os.environ["CUDA_VISIBLE_DEVICE"] = "0"
import numpy as np
import keras.backend as K
from keras import layers
from keras.models import Model, load_model
from keras.layers.advanced_activations import PReLU
from keras.layers.convolutional import Conv2D, MaxPooling2D, DepthwiseConv2D, Conv3D
from keras.layers.normalization import BatchNormalization
from keras.layers import ReLU, dot, Dropout, GaussianNoise, Input, Activation, Reshape, Lambda, multiply, \
    Conv2DTranspose, UpSampling2D, concatenate, add, Dense, GlobalMaxPooling2D, GlobalAveragePooling2D, SeparableConv2D, \
    Multiply, Concatenate, Permute, RepeatVector, MaxPool3D
from keras.optimizers import SGD
from keras.regularizers import l2
from keras.utils import plot_model, multi_gpu_model

from losses import *

from  keras.backend import mean,squeeze,expand_dims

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

    def convBlock(self, x, n_filters, n_convs=2, dim2=False, padding='same'):
        for i in range(n_convs):
            if dim2:
                x = Conv3D(n_filters, (3, 3, 1), strides=1, padding=padding)(x)
            else:
                x = Conv3D(n_filters, 3, strides=1, padding=padding)(x)
            x = BatchNormalization(axis=-1)(x)
            # x = PReLU()(x)
            x = ReLU()(x)
        return x

    def unet(self, inputs):


        features = []

        # L1
        x = self.convBlock(inputs, 16, dim2=True)  # (?, 512, 512, 5, 16)
        features.append(x)
        x = MaxPool3D(pool_size=(2, 2, 1), padding='same')(x)  # (?, 256, 256, 5, 16)

        # L2
        x = self.convBlock(x, 32, dim2=True)  # (?, 256, 256, 5, 32)
        features.append(x)
        x = MaxPool3D(pool_size=(2, 2, 1), padding='same')(x)  # (?, 128, 128, 5, 32)

        # L3
        x = self.convBlock(x, 64, padding='same')  # (?, 128, 128, 5, 64)
        features.append(x)
        x = MaxPool3D(pool_size=3, strides=2, padding='same')(x)  # (?, 64, 64, 3, 64)

        # L4
        x = self.convBlock(x, 128, padding='same')  # (?, 64, 64, 3, 128)
        features.append(x)
        x = MaxPool3D(pool_size=3, strides=2, padding='same')(x)  # (?, 32, 32, 2, 128)

        # L5
        amp5, x = self.attentionModule(x)
        x = self.convBlock(x, 256)  # (?, 32, 32, 2, 256)

        # d-L4
        x = Lambda(self.resize_trilinear, arguments={'factors': (2, 2, 2)})(x)
        x = Conv3D(128, 3, strides=1, padding='same')(x)
        f4 = Lambda(tf.pad, arguments={'paddings': [[0, 0], [0, 0], [0, 0], [0, 1], [0, 0]]})(features[3])
        x = concatenate([x, f4], axis=-1)
        amp4, x = self.attentionModule(x)
        x = self.convBlock(x, 128)
        x = Lambda(lambda x: x[:, :, :, :3, :], name='slice_1')(x)  # (?, 64, 64, 3, 128)

        # d-L3
        x = Lambda(self.resize_trilinear, arguments={'factors': (2, 2, 2)})(x)
        x = Conv3D(64, 3, strides=1, padding='same')(x)
        f3 = Lambda(tf.pad, arguments={'paddings': [[0, 0], [0, 0], [0, 0], [0, 1], [0, 0]]})(features[2])
        x = concatenate([x, f3], axis=-1)
        amp3, x = self.attentionModule(x)
        x = self.convBlock(x, 64)
        x = Lambda(lambda x: x[:, :, :, :5, :], name='slice_2')(x)  # # (?, 128, 128, 5, 128)

        # d-L2
        x = Lambda(self.resize_trilinear, arguments={'factors': (2, 2, 1)})(x)
        x = Conv3D(32, (3, 3, 1), strides=1, padding='same')(x)
        x = concatenate([x, features[1]], axis=-1)
        amp2, x = self.attentionModule(x, dim2=True)
        x = self.convBlock(x, 32, dim2=True)

        # d-L1
        x = Lambda(self.resize_trilinear, arguments={'factors': (2, 2, 1)})(x)
        x = Conv3D(16, (3, 3, 1), strides=1, padding='same')(x)
        x = concatenate([x, features[0]], axis=-1)
        amp1, x = self.attentionModule(x, dim2=True)
        x = self.convBlock(x, 16, dim2=True)

        # head
        x = Conv3D(4, (3, 3, 1), strides=1, padding='same', activation='sigmoid')(x)


        return x


    def attentionModule(x, dim2=False):
        inpt = x
        channels = x._keras_shape[-1]
        if dim2:
            x = Conv3D(channels // 2, (3, 3, 1), strides=1, padding='same')(x)
        else:
            x = Conv3D(channels // 2, 3, strides=1, padding='same')(x)
        x = ReLU()(x)
        if dim2:
            x = Conv3D(1, (3, 3, 1), strides=1, padding='same')(x)
        else:
            x = Conv3D(1, 3, strides=1, padding='same')(x)
        atten_map = Activation('sigmoid')(x)
        x = multiply([inpt, atten_map])
        x = add([inpt, x])
        return atten_map, x

    def resize_trilinear(inputs, factors):
        num_batches, depth, height, width, num_channels = K.int_shape(inputs)
        dtype = inputs.dtype
        output_depth, output_height, output_width = [int(s * f) for s, f in zip([depth, height, width], factors)]

        # resize y-z
        squeeze_b_x = tf.reshape(inputs, [-1, height, width, num_channels])
        resize_b_x = tf.cast(tf.image.resize_bilinear(squeeze_b_x, [output_height, output_width], align_corners=True,
                                                      half_pixel_centers=True), dtype=dtype)
        resume_b_x = tf.reshape(resize_b_x, [-1, depth, output_height, output_width, num_channels])

        # resize x
        reoriented = tf.transpose(resume_b_x, [0, 3, 2, 1, 4])
        squeeze_b_z = tf.reshape(reoriented, [-1, output_height, depth, num_channels])
        resize_b_z = tf.cast(tf.image.resize_bilinear(squeeze_b_z, [output_height, output_depth], align_corners=True,
                                                      half_pixel_centers=True), dtype=dtype)
        resume_b_z = tf.reshape(resize_b_z, [-1, output_width, output_height, output_depth, num_channels])

        # reorient back
        output = tf.transpose(resume_b_z, [0, 3, 2, 1, 4])
        return output

















