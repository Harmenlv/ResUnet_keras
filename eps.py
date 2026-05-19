from glob import *
from os import system
fileList = glob('C:/Users/sun/Desktop/eps/*.pdf')
for f in fileList:
  system('pdftops -eps {0}'.format(f))