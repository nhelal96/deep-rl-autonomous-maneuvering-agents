import cv2 as cv
import numpy as np


def show(img,t='',p=False):
    if not p:
        cv.imshow(t,img)
        cv.waitKey(1)
        # cv.destroyAllWindows()
    # else:
    #     plt.imshow(img)
    #     plt.show()

def get_channel(img,color,threshold,channel):
    res=cv.cvtColor(img,color)
    extracted_channel=res[:,:,channel]
    out=np.zeros_like(extracted_channel)
    out[(extracted_channel>=threshold[0]) & (extracted_channel<=threshold[1])]=255
    return out

def get_yellow(img):
    hsv=cv.cvtColor(img,cv.COLOR_BGR2HSV)
    mask1=(hsv[:,:,0]>=0)&(hsv[:,:,0]<=65)
    mask2=(hsv[:,:,1]>=50)&(hsv[:,:,1]<=100)
    out=np.zeros_like(img)
    out[mask1&mask2]=[255,255,255]
    out=cv.bitwise_and(img,out)
    return out

def get_white(img):
    n=130
    mask=(img[:,:,0]<n)|(img[:,:,1]<n)|(img[:,:,2]<n)
    out=np.zeros_like(img)
    out[~mask]=[255,255,255]
    out=cv.bitwise_and(img,out)
    return out


def get_color_mix(img):
    yellow=get_yellow(img)
    white=get_white(img)
    out=cv.bitwise_or(yellow,white)
    out=cv.cvtColor(out,cv.COLOR_BGR2GRAY)
    return out


def combined_masks(wrapped):
    masked2=get_color_mix(wrapped)
    return masked2