import numpy as np

'''
# datapath = '/media/cad/c5290228-7b88-43ba-809c-870ee6577d2c/data/lvxiaogang/brain segmentation/Brain-tumor-segmentation-master_test/Brain-tumor-segmentation-master/y_training.npy'
datapath = 'Data/result_1/y_training.npy'
label = np.load(datapath)
print(label[0,1,1,:])
print(label[6,1,1,:])
print(label.shape)
# 98112, 128, 128, 4
percents = []
for i in range(label.shape[0]):
    percents.append(np.sum(label[i,:,:,1:])/(128*128))

percents_array = np.array(percents)
print(percents_array.shape)

print(len(np.where(percents_array==0)[0])/percents_array.shape[0])
print(len(np.where(percents_array>0)[0])/percents_array.shape[0])
print(len(np.where(percents_array==1)[0])/percents_array.shape[0])

print(np.mean(percents_array))
print(np.median(percents_array))

'''



