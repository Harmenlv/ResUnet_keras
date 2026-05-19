# encoding:utf-8
import pandas as pd
import matplotlib.pyplot as plt

# 读取数据
datafile = u'D:\data\TC dice - ARF.xlsx'
data = pd.read_excel(datafile)
fig, axes = plt.subplots(1, 4)
color = dict(boxes='DarkGreen', whiskers='DarkOrange',
             medians='DarkBlue', caps='Red')
# boxes表示箱体，whisker表示触须线
# medians表示中位数，caps表示最大与最小值界限

data.plot(kind='box', ax=axes, subplots=True,
          title='TC Dice score', color=color, sym='r+')
# sym参数表示异常值标记的方式

axes[0].set_ylabel('U-Net')
axes[1].set_ylabel('ResU-Net')
axes[2].set_ylabel('AttentionU-Net')
axes[3].set_ylabel('ARFU-net')

fig.subplots_adjust(wspace=1, hspace=1)  # 调整子图之间的间距
fig.savefig('TC dice ARF.png')  # 将绘制的图片保存为p2.png

