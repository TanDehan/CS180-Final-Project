"""Automatic graph-cut initialization and short-term motion-aligned matte memory."""
import cv2
import numpy as np


def refine_cutout(frame, background, semantic, motion, prior=None, envelope=None):
    """Fit foreground/background color models inside a narrow uncertain band."""
    support = semantic > 40
    if prior is not None:
        support |= prior > 100
    x,y,w,h = cv2.boundingRect(support.astype(np.uint8))
    if w*h < 12:
        return semantic
    margin = max(5,round(h*.08))
    roi = np.s_[max(y-margin,0):y+h+margin, max(x-margin,0):x+w+margin]
    color = frame[roi]
    prob = semantic[roi]
    motion = motion[roi] > 0
    old = prior[roi] if prior is not None else np.zeros_like(prob)
    delta = cv2.absdiff(color,background[roi]).max(axis=2)
    radius = min(12,max(3,round(h*.07)))
    brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,2*radius+1))
    band = cv2.dilate(np.uint8(prob>30),brush)>0
    if envelope is not None:
        band |= (envelope[roi]>0) & (delta>13)
    band |= (old>80) & (delta>12)
    labels = np.zeros_like(prob)
    labels[band] = cv2.GC_PR_BGD
    probable = (prob>83) | ((old>100)&(delta>12)) | (motion & (delta>18))
    labels[band & probable] = cv2.GC_PR_FGD
    labels[(prob>210)&(delta>13)] = cv2.GC_FGD
    if not np.any(labels==cv2.GC_FGD) or np.count_nonzero(labels==0)<6:
        return semantic
    cv2.grabCut(color, labels, None, np.zeros((1,65)),np.zeros((1,65)),2,cv2.GC_INIT_WITH_MASK)
    inside=(labels%2).astype(np.float32)
    # Guided feathering: local linear regression against source luminance.
    guide=cv2.cvtColor(color,cv2.COLOR_BGR2GRAY).astype(np.float32)/255
    avg=lambda im: cv2.blur(im,(5,5))
    lum,alpha=avg(guide),avg(inside)
    slope=(avg(guide*inside)-lum*alpha)/(np.maximum(0,avg(guide*guide)-lum*lum)+0.001)
    edge=np.clip(avg(slope)*guide+avg(alpha-slope*lum),0,1)
    out=np.zeros_like(semantic)
    out[roi]=np.uint8(255*np.maximum(edge, (prob/255)*.82))
    return out


class MatteMemory:
    def __init__(self):
        self.reset()

    def reset(self):
        self.gray = self.alpha = None
        self.gap = 0

    def predict(self, frame):
        gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        prior = None
        if self.alpha is not None:
            # Backward flow samples the previous mask in current coordinates.
            flow = cv2.calcOpticalFlowFarneback(gray,self.gray,None,.5,3,19,3,5,1.2,0)
            yy,xx=np.indices(gray.shape,dtype=np.float32)
            mx,my=xx+flow[:,:,0],yy+flow[:,:,1]
            warped=cv2.remap(self.gray,mx,my,cv2.INTER_LINEAR)
            prior=cv2.remap(self.alpha,mx,my,cv2.INTER_LINEAR)
            prior[cv2.absdiff(warped,gray)>27]=0
        self.gray=gray
        return prior

    def update(self, alpha, detected):
        self.gap = 0 if detected else self.gap+1
        self.alpha = alpha if self.gap<=2 and np.any(alpha) else None
