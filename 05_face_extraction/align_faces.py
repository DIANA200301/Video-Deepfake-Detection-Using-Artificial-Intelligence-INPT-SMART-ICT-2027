"""Deterministic main-face selection and five-point similarity alignment."""
import numpy as np
import cv2

# Symmetric normalized targets in the inner square before margin.
TEMPLATE = np.array([[.30,.36],[.70,.36],[.50,.55],[.34,.74],[.66,.74]])


def select(boxes, scores, points, shape, threshold):
    """Prefer largest visible area, then confidence, then leftmost box."""
    h,w = shape[:2]
    choices = []
    status = "no_face"
    if boxes is None:
        return None, status
    for box, score, pts in zip(boxes,scores,points):
        box, pts = np.asarray(box,float), np.asarray(pts,float)
        if status == "no_face":
            status = "invalid_geometry"
        if (box.shape != (4,) or pts.shape != (5,2) or
                not np.isfinite(np.r_[box,pts.ravel(),score]).all() or not 0 <= score <= 1):
            continue
        x,y,u,v = box
        width,height = min(w,u)-max(0,x),min(h,v)-max(0,y)
        if min(width,height) < 5 or np.any(pts < 0) or np.any(pts >= [w,h]):
            continue
        if score < threshold:
            status = "below_threshold"
            continue
        choices.append((width*height,float(score),-x,box,pts))
    if not choices:
        return None, status
    _,score,_,box,pts = max(choices,key=lambda item:item[:3])
    return (box,score,pts),"ok"


def similarity(points: np.ndarray, margin: float) -> np.ndarray:
    """Fit orientation-preserving scale, rotation and translation by least squares."""
    target = 223*(TEMPLATE+margin)/(1+2*margin)
    x,y = points.T
    a = np.zeros((10,4))
    a[::2] = np.column_stack((x,-y,np.ones(5),np.zeros(5)))
    a[1::2] = np.column_stack((y,x,np.zeros(5),np.ones(5)))
    (s,t,u,v),_,rank,_ = np.linalg.lstsq(a,target.ravel(),rcond=None)
    matrix = np.array([[s,-t,u],[t,s,v]])
    mapped = points @ matrix[:,:2].T + matrix[:,2]
    if (rank < 4 or np.linalg.norm(points[0]-points[1]) < 3 or
            np.any(mapped < 8) or np.any(mapped > 215) or
            np.max(np.linalg.norm(mapped-target,axis=1)) > 32):
        raise ValueError("unreliable_alignment")
    return matrix


def align(rgb: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Sample the original RGB image once, padding exterior pixels with black."""
    return cv2.warpAffine(rgb,matrix,(224,224),flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT)
