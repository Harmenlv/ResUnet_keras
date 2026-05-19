#?encoding:?utf-8
import numpy as np
import random
from glob import glob
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import SimpleITK as sitk
from evaluation_metrics import *
# from model import Unet_model
from model_rbf import Unet_model
# from model_01 import Unet_model
import nibabel as nib
from libtiff import TIFF

import time

# from keras.utils import plot_model, multi_gpu_model
import tensorflow as tf
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
  try:
    for gpu in gpus:
      tf.config.experimental.set_memory_growth(gpu, True)
  except RuntimeError as e:
    print(e)


class Prediction(object):

    def __init__(self, batch_size_test, load_model_path):

        self.batch_size_test = batch_size_test
        unet = Unet_model(img_shape=(240, 240, 4), load_model_weights=load_model_path)
        self.model = unet.model
        # self.parallel_model = multi_gpu_model(self.model, gpus=2)
        print('U-net CNN compiled!\n')

    def predict_volume(self, filepath_image, show):

        '''
        segment the input volume
        INPUT   (1) str 'filepath_image': filepath of the volume to predict
                (2) bool 'show': True to ,
        OUTPUt  (1) np array of the predicted volume
                (2) np array of the corresping ground truth
        '''

        # read the volume
        #
        flair = glob(filepath_image + '/*_flair.nii.gz')
        t2 = glob(filepath_image + '/*_t2.nii.gz')
        # gt = glob(filepath_image + '/*_seg.nii.gz')
        t1s = glob(filepath_image + '/*_t1.nii.gz')
        t1c = glob(filepath_image + '/*_t1ce.nii.gz')
        t1s.sort(key=lambda x: x.split('/')[-1][0])
        t1 = [scan for scan in t1s if scan not in t1c]
        if (len(flair) + len(t2) + len(t1) + len(t1c)) < 4:
            print("there is a problem here!!! the problem lies in this patient :")
        scans_test = [flair[0], t1[0], t1c[0], t2[0]]
        # scans_test = [flair[0], t1[1], t1c[0], t2[0], gt[0]]



        test_im = [sitk.GetArrayFromImage(sitk.ReadImage(scans_test[i])) for i in range(len(scans_test))]

        test_im = np.array(test_im).astype(np.float32)
        test_image = test_im[0:4]
        # gt = test_im[-1]
        # gt[gt == 4] = 3

        # normalize each slice following the same scheme used for training
        test_image = self.norm_slices(test_image)

        # transform teh data to channels_last keras format
        test_image = test_image.swapaxes(0, 1)
        test_image = np.transpose(test_image, (0, 2, 3, 1))

        if show:
            verbose = 1
        else:
            verbose = 0
        # predict classes of each pixel based on the model

        prediction = self.model.predict(test_image, batch_size=self.batch_size_test, verbose=verbose)
        # prediction = self.parallel_model.predict(test_image, batch_size=self.batch_size_test, verbose=verbose)

        prediction = np.argmax(prediction, axis=-1)
        prediction = prediction.astype(np.uint8)
        # reconstruct the initial target values .i.e. 0,1,2,4 for prediction and ground truth
        prediction[prediction == 3] = 4
        # gt[gt == 3] = 4

        return np.array(prediction)




    def evaluate_segmented_volume(self, result_time, filepath_image, save, show, save_path):
        '''
        computes the evaluation metrics on the segmented volume
        INPUT   (1) str 'filepath_image': filepath to test image for segmentation, including file extension
                (2) bool 'save': whether to save to disk or not
                (3) bool 'show': If true, prints the evaluation metrics
        OUTPUT np array of all evaluation metrics
        '''

        start = time.time()
        predicted_images = self.predict_volume(filepath_image, show)
        end = time.time()
        print('time:', end - start)
        result_time += int(end - start)
        if save:

            tmp = sitk.GetImageFromArray(predicted_images)

            tmp.SetOrigin([0,-239,0])

            sitk.WriteImage(tmp, 'E:/result-rfb-gc/{}.nii.gz'.format(save_path))

    def predict_multiple_volumes(self, filepath_volumes, save, show):

        results, Ids = [], []
        result_time = 0
        for patient in filepath_volumes:
            tmp1 = patient.split('/')
            print("Volume ID: ", tmp1[-2] + '/' + tmp1[-1])

            tmp = self.evaluate_segmented_volume(result_time, patient, save=save, show=show,
                                                 save_path=os.path.basename(patient))


    def norm_slices(self, slice_not):
        '''
            normalizes each slice, excluding gt
            subtracts mean and div by std dev for each slice
            clips top and bottom one percent of pixel intensities
        '''
        normed_slices = np.zeros((4, 155, 240, 240))
        for slice_ix in range(4):
            normed_slices[slice_ix] = slice_not[slice_ix]
            for mode_ix in range(155):
                normed_slices[slice_ix][mode_ix] = self._normalize(slice_not[slice_ix][mode_ix])

        return normed_slices

    def _normalize(self, slice):

        b = np.percentile(slice, 99)
        t = np.percentile(slice, 1)
        slice = np.clip(slice, t, b)
        image_nonzero = slice[np.nonzero(slice)]

        if np.std(slice) == 0 or np.std(image_nonzero) == 0:
            return slice
        else:
            tmp = (slice - np.mean(image_nonzero)) / np.std(image_nonzero)
            tmp[tmp == tmp.min()] = -9
            return tmp


if __name__ == "__main__":
    # set arguments
    # model_to_load= "/media/cad/c5290228-7b88-43ba-809c-870ee6577d2c/data/lvxiaogang/brain segmentation/Brats-tumor-sgementation-net-BraTS2017/model/03/ResUnet.03.hdf5"
    model_to_load = "E:/data/rbf-gcUNET.05.hdf5"

    # paths for the testing data
    # path_HGG = glob('/media/cad/c5290228-7b88-43ba-809c-870ee6577d2c/data/lvxiaogang/brain dataset/BraTS-2017/Brats17TrainingData/HGG/**')
    # path_HGG = glob('Data/test_2017/HGG/**')
    # path_LGG = glob('/media/cad/c5290228-7b88-43ba-809c-870ee6577d2c/data/lvxiaogang/brain dataset/BraTS-2017/Brats17TrainingData/LGG/**')
    # path_LGG = glob('Data/test_2017/LGG/**')
    # path = glob('/media/cad/c5290228-7b88-43ba-809c-870ee6577d2c/data/lvxiaogang/brain segmentation/Brain-tumor-segmentation-master/Brain-tumor-segmentation-master/dataresult/**')
    # path = glob('Data/testdata_1/**')

    # test_path = glob('Data/testdata_1/**')
    # path_HGG = glob('/media/cad/c5290228-7b88-43ba-809c-870ee6577d2c/data/lvxiaogang/brain dataset/BraTS-2017/Brats17ValidationData/**')
    # path_HGG = glob('/media/cad/c5290228-7b88-43ba-809c-870ee6577d2c/data/JiangZongKang/ResUnet_keras/data/MICCAI_BraTS_2019_Data_Validation /**')
    path_HGG = glob('E:/data/MICCAI_BraTS_2018_Data_Validation/**')
    # path_LGG = glob('/media/cad/c5290228-7b88-43ba-809c-870ee6577d2c/data/jzk/BratS2017/test/LGG/**')
    # test_path = glob('/home/cad/jzk/data/MICCAI_BraTS_2018_Data_Validation/**')
    # test_path = path_HGG + path_LGG
    test_path = path_HGG

    np.random.seed(2022)
    np.random.shuffle(test_path)

    # compile the model  2
    brain_seg_pred = Prediction(batch_size_test=10, load_model_path=model_to_load)

    # predicts each volume and save the results in np array
    # brain_seg_pred.predict_multiple_volumes(test_path[200:290],save=False,show=True)
    # brain_seg_pred.predict_multiple_volumes(test_path[200:290],save = True, show=True)
    brain_seg_pred.predict_multiple_volumes(test_path, save=True, show=True)



