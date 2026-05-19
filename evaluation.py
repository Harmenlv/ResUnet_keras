# encoding: utf-8
'''
@version: v1.0
@author: Jason
@time: 2018/8/15 17:28
@email: xinchaocheng.jason@gmail.com
'''

import os
import numpy as np
import nibabel


def load_nifty_volume_as_array(filename):
    """
    load nifty image into numpy array, and transpose it based on the [z,y,x] axis order
    The output array shape is like [Depth, Height, Width]
    inputs:
        filename: the input file name, should be *.nii or *.nii.gz
    outputs:
        data: a numpy data array
    """
    img = nibabel.load(filename)
    data = img.get_data()
    data = np.transpose(data, [2, 1, 0])  # 数据处理过程
    # print(f'data unique is {np.unique(data)}')
    return data


def binary_dice3d(s, g):
    """
    dice score of 3d binary volumes
    inputs:
        s: segmentation volume
        g: ground truth volume
    outputs:
        dice: the dice score
    """
    smooth = 1e-5
    assert (len(s.shape) == 3)

    [Ds, Hs, Ws] = s.shape
    [Dg, Hg, Wg] = g.shape
    assert (Ds == Dg and Hs == Hg and Ws == Wg)

    # True False to 0 1
    s = s + 0
    g = g + 0

    prod = s * g
    intersection = prod.sum()


    # 0: iou 1:dice_coe
    t = 1

    if t == 0:
        union = s + g
        union[union>0] = 1
        union = union.sum()
        dice = (intersection + smooth) / (union + smooth)
    else:
        s1 = s.sum()
        s2 = g.sum()
        dice = (2.0 * intersection + smooth) / (s1 + s2 + smooth)

    return dice


# 计算dice 的值
def dice_of_brats_data_set(test_file_folder, type_idx):
    sample_list = []
    for dirpath, dirnames, files in os.walk(test_file_folder):

        sample_list.append(files)

    sample_name_list = []
    for name in sample_list[0]:
        if name[-2:] == 'gz':
            sample_name_list.append(name[0:-7])
    print(f'sample name list is {sample_name_list}')

    # s_folder = 'D:\jason\BraTS-2018/test\output/'
    s_folder = '/media/cad/c5290228-7b88-43ba-809c-870ee6577d2c/data/lvxiaogang/brain segmentation/Brain-tumor-segmentation-master/Brain-tumor-segmentation-master/Predic_Result/'
    g_folder = '/media/cad/c5290228-7b88-43ba-809c-870ee6577d2c/data/lvxiaogang/brain segmentation/Brain-tumor-segmentation-master/Brain-tumor-segmentation-master/dataresult/'

    dice_all_data = []
    for i in range(len(sample_name_list)):
        s_name = os.path.join(s_folder, sample_name_list[i] + '.nii.gz')
        gt_folder = os.path.join(g_folder, sample_name_list[i])
        g_name = os.path.join(gt_folder, sample_name_list[i] + '_seg.nii.gz')

        s_volume = load_nifty_volume_as_array(s_name)
        g_volume = load_nifty_volume_as_array(g_name)

        dice_one_volume = []
        if (type_idx == 0):  # whole tumor
            temp_dice = binary_dice3d(s_volume > 0, g_volume > 0)
            dice_one_volume = [temp_dice]
        elif (type_idx == 1):  # tumor core
            s_volume[s_volume == 2] = 0
            g_volume[g_volume == 2] = 0
            temp_dice = binary_dice3d(s_volume > 0, g_volume > 0)
            dice_one_volume = [temp_dice]
        else:
            for label in [1, 2, 4]:  # dice of each class
                temp_dice = binary_dice3d(s_volume == label, g_volume == label)
                dice_one_volume.append(temp_dice)
        dice_all_data.append(dice_one_volume)
    return dice_all_data


if __name__ == '__main__':
    # root_folder = '/media/cad/c5290228-7b88-43ba-809c-870ee6577d2c/data/lvxiaogang/brain segmentation/Brain-tumor-segmentation-master/Brain-tumor-segmentation-master'
    # test_file_folder = root_folder + '/Predic_Result/'
    test_file_folder = '/media/cad/c5290228-7b88-43ba-809c-870ee6577d2c/data/lvxiaogang/brain segmentation/Brain-tumor-segmentation-master/Brain-tumor-segmentation-master/Predic_Result/'

    test_types = ['whole', 'core', 'all']
    for type_idx in range(3):
        dice = dice_of_brats_data_set(test_file_folder, type_idx)
        dice = np.asarray(dice)
        dice_mean = dice.mean(axis=0)
        dice_std = dice.std(axis=0)
        test_type = test_types[type_idx]
        # np.savetxt(root_folder + 'evaluation' + '/dice_{0:}.txt'.format(test_type), dice)
        # np.savetxt(root_folder + 'evaluation' + '/dice_{0:}_mean.txt'.format(test_type), dice_mean)
        # np.savetxt(root_folder + 'evaluation' + '/dice_{0:}_std.txt'.format(test_type), dice_std)
        print('tissue type', test_type)
        if (test_type == 'all'):
            print('tissue label', [1, 2, 4])
        print('dice mean  ', dice_mean)
        print('dice std   ', dice_std)




