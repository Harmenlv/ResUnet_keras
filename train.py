import os

from tensorflow.contrib import slim

os.environ["CUDA_VISIBLE_DEVICE"] = "0"
os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'
import json
import tensorflow as tf
from keras.models import model_from_json,load_model
from keras.preprocessing.image import ImageDataGenerator
from keras.callbacks import ModelCheckpoint, Callback, LearningRateScheduler
from model_rbf import Unet_model
from keras.callbacks import TensorBoard
from keras.utils import plot_model, multi_gpu_model
from keras.optimizers import SGD
from losses import *


# SGDLearningRateTracker
class SGDLearningRateTracker(Callback):
    def on_epoch_begin(self, epoch, logs={}):
        optimizer = self.model.optimizer
        lr = K.get_value(optimizer.lr)
        # lr = 0.0075
        decay = K.get_value(optimizer.decay)
        lr = lr/10
        decay = decay*10
        K.set_value(optimizer.lr, lr)
        K.set_value(optimizer.decay, decay)
        print('LR changed to:', lr)
        print('Decay changed to:', decay)


class Training(object):

    def __init__(self, batch_size, nb_epoch, load_model_resume_training=None):

        self.batch_size = batch_size
        self.nb_epoch = nb_epoch

        # loading model from path to resume previous training without recompiling the whole model
        if load_model_resume_training is not None:
            self.model = load_model(load_model_resume_training,
                                    custom_objects={'gen_dice_loss': gen_dice_loss, 'dice_whole_metric': dice_whole_metric, 'dice_core_metric':dice_core_metric, 'dice_en_metric':dice_en_metric})
            print("pre-trained model loaded!")
        else:
            ResUnet = Unet_model(img_shape=(128, 128, 4))

            self.model = ResUnet.model
            # self.parallel_model = multi_gpu_model(self.model, gpus=2)


            print("U-net CNN compiled!")
        print(self.model.summary())  # print model

        #
        # X_patches, X_test, Y_labels, y_test = train_test_split(X_patches, Y_labels, test_state= 0.25, random_state = 0)

    def fit_unet(self, X33_train, Y_train):

        train_generator = self.img_msk_gen(X33_train, Y_train, 9999)

        checkpointer = ModelCheckpoint(filepath='D:/deep learning/CPBUNET.{epoch:02d}.hdf5', verbose=1, monitor='dice_whole_metric', mode='max')

        # self.model
        # tf.config.experimental_run_functions_eagerly(True)
        self.model.fit_generator(train_generator,
                                 steps_per_epoch=len(X33_train)//self.batch_size,
                                 epochs=self.nb_epoch,
                                 # validation_steps = 50,
                                 # validation_data = val_generator
                                 verbose=1,
                                 callbacks=[checkpointer, SGDLearningRateTracker(), TensorBoard(log_dir="E:/logs")])

    def img_msk_gen(self, X33_train, Y_train, seed):
        '''
        a custom generator that performs data augmentation on both patches and their corresponding targets (masks)
        '''

        datagen = ImageDataGenerator(horizontal_flip=True, data_format="channels_last")
        datagen_msk = ImageDataGenerator(horizontal_flip=True,data_format="channels_last")
        image_generator = datagen.flow(X33_train, batch_size=self.batch_size, seed=seed)
        y_generator = datagen_msk.flow(Y_train, batch_size=self.batch_size, seed=seed)

        # data = zip(image_generator, y_generator)
        # return data
        while True:
            yield(image_generator.next(), y_generator.next())
            # yield(data_generator.next())



    def save_model(self, model_name):
        '''
        INPUT string 'model_name': path where to save model and weights, without extension
        Saves current model as json and weights as h5df file
        '''

        model_tosave = '{}.json'.format(model_name)
        weights = '{}.hdf5'.format(model_name)
        json_string = self.model.to_json()
        self.model.save_weights(weights)
        with open(model_tosave, 'w') as f:
            json.dump(json_string, f)
        print('Model saved.')

    def load_model(self, model_name):

        '''
        Load a model
        INPUT  (1) string 'model_name': filepath to model and weights, not including extension
        OUTPUT: Model with loaded weights. can fit on model using loaded_model=True in fit_model method
        '''

        print('Loading model {}'.format(model_name))
        model_toload = '{}.json'.format(model_name)
        weights = '{}.hdf5'.format(model_name)
        with open(model_toload) as f:
            m = next(f)
        model_comp = model_from_json(json.loads(m))
        model_comp.load_weights(weights)
        print('Model loaded.')
        self.model = model_comp
        return model_comp


if __name__ == "__main__":


    brain_seg = Training(batch_size=10, nb_epoch=5)  # 10


    print("number of trainabale parameters:", brain_seg.model.count_params())


    X_patches = np.load("D:/deep learning/x_training_18.npy").astype(np.float32)
    Y_labels = np.load("D:/deep learning/y_training_18.npy").astype(np.uint8)


    X_patches = np.squeeze(X_patches)

    print("loading patches done\n")

    brain_seg.fit_unet(X_patches, Y_labels)
























































































