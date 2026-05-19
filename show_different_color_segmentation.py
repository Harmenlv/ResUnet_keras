# encoding: utf-8
'''
@version: v1.0
@author: JiangZongKang
@time: 2019/10/7 17:07
@email: jiangzk2018@gmail.com
'''

import numpy as np
from skimage import color, img_as_float
from skimage.exposure import adjust_gamma
import SimpleITK as sitk
import os
from skimage import io
import matplotlib.pyplot as plt
import imageio
from imgaug import augmenters as iaa

def show_segmented_image(orig_img, pred_img):
    
    # Show the prediction over the original image
    # INPUT:
    #     1)orig_img: the test image, which was used as input
    #     2)pred_img: the prediction output
    # OUTPUT:
    #     segmented image rendering
    
    orig_img = sitk.GetArrayFromImage(sitk.ReadImage(orig_img))
    pred_img = sitk.GetArrayFromImage(sitk.ReadImage(pred_img))
    orig_img = orig_img/np.max(orig_img)
    ones = np.argwhere(pred_img == 1)
    twos = np.argwhere(pred_img == 2)
    fours = np.argwhere(pred_img == 4)
    gray_img = img_as_float(orig_img)
    image = adjust_gamma(color.gray2rgb(gray_img), 1)
    sliced_image = image.copy()
    red_multiplier = [1, 0.2, 0.2]
    yellow_multiplier = [1,1,0.25]
    green_multiplier = [0.35,0.75,0.25]

        # change colors of segmented classes
    for i in range(len(ones)):
        sliced_image[ones[i][0]][ones[i][1]][ones[i][2]] = red_multiplier
    for i in range(len(twos)):
        sliced_image[twos[i][0]][twos[i][1]][twos[i][2]] = green_multiplier
    for i in range(len(fours)):
        sliced_image[fours[i][0]][fours[i][1]][fours[i][2]] = yellow_multiplier
    return sliced_image


def save_visual_examples(input_dir, output_dir, case_number, z_number, save):

    save_dir = os.path.join(output_dir, 'case_images/case_{}'.format(case_number))
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    for i in ['flair', 't1', 't1ce', 't2']:
        img = sitk.GetArrayFromImage(sitk.ReadImage(input_dir + '_{}.nii.gz'.format(i)))
        img = img / np.max(img)
        gray_img = img_as_float(img)
        img = adjust_gamma(color.gray2rgb(gray_img), 1)
        z = z_number
        slice = img[z, :, :]
        io.imsave(save_dir + '/{}.png'.format(i), slice)

    #gt专用
    gt = show_segmented_image(input_dir + '_flair.nii.gz', input_dir + '_seg.nii.gz')
    gt = gt[z_number, :, :, :]
    plt.imshow(gt)
    plt.show()
    io.imsave(save_dir + '/gt.png', gt)

    #预测专用
    #pred = show_segmented_image(input_dir + '_flair.nii.gz', input_dir + '.nii.gz')
    #pred = pred[z_number, :, :, :]
    #io.imsave(save_dir + '/pred.png', pred)

    flair = imageio.imread(save_dir + '/flair.png')
    t1 = imageio.imread(save_dir + '/t1.png')
    t1ce = imageio.imread(save_dir + '/t1ce.png')
    t2 = imageio.imread(save_dir + '/t2.png')
    gt = imageio.imread(save_dir + '/gt.png')
    #pred = imageio.imread(save_dir + '/pred.png')

    #验证输入用
    images = [flair, t1, t1ce, t2]

    #训练输入用
    #images = [flair, t1, t1ce, t2, gt]

    #输出加预测图
    #images = [flair, t1, t2, t1ce,pred]

    seq = iaa.Sequential([
        # 说明一下Crop函数中的参数设置，其中percent(上，右，下，左)进行放大图像，keep_size代表是否保持原来的大小，False是不保留原有大小
        # 如果不使用Crop函数会导致切片之间间距太大，没有充满整个图片，脑肿瘤切片只是在整个图片的中间位置，看起来很难看
        iaa.Crop(percent=(0.17,0.19,0.13,0.19), keep_size=False)])
    images_aug = seq.augment_images(images)
    io.imsave(save_dir + '/case_{}.png'.format(case_number), np.hstack(images_aug))

    if save == True:

        case_1 = imageio.imread(output_dir + '/case_images/case_1/case_1.png')
        case_2 = imageio.imread(output_dir + '/case_images/case_2/case_2.png')
        case_3 = imageio.imread(output_dir + '/case_images/case_3/case_3.png')
        case_4 = imageio.imread(output_dir + './case_images/case_4/case_4.png')
        case_5 = imageio.imread(output_dir + '/case_images/case_5/case_5.png')
        images = [case_1, case_2, case_3, case_4, case_5]
        print(case_1.shape, case_2.shape, case_3.shape, case_4.shape, case_5.shape)
        io.imsave(output_dir + '/case_images/case_example.png', np.vstack(images))

if __name__ == '__main__':

    #输入路径，保存路径
    save_visual_examples(r'D:\deep learning\MICCAI_BraTS_2018_Data_Training\HGG\Brats18_CBICA_ABE_1\Brats18_CBICA_ABE_1', 'D:/deep learning/MICCAI_BraTS_2018_Data_Training/out', 1, 97, False)

    #print(np.hstack(images_aug).shape)





