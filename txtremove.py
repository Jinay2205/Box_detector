import os
import shutil

for i in os.listdir('/Users/jinayshah/Desktop/Boxes/Images/HULbox'):
    file = os.path.join('/Users/jinayshah/Desktop/Boxes/Images/HULbox',i)
    if i.endswith('txt') :
        os.remove(file)