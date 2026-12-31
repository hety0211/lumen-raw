"""Offline FFDNet color denoising, overlapping tiles and optional ONNX CUDA."""
import numpy as np
from .i18n import tr


def session(cuda=True):
    from . import ai_models, compute
    return compute.session(ai_models.path('ffdnet-color.onnx'),cuda)


def noise_level(rgb):
    """Robust Haar high-frequency noise estimate from full-resolution patches."""
    h,w=rgb.shape[:2];estimates=[]
    for cy in (.2,.5,.8):
        for cx in (.2,.5,.8):
            y=max(0,min(h-256,round(h*cy)-128));x=max(0,min(w-256,round(w*cx)-128))
            patch=rgb[y:y+256,x:x+256]
            ph,pw=patch.shape[:2];patch=patch[:ph//2*2,:pw//2*2]
            if patch.size:
                hh=(patch[::2,::2]+patch[1::2,1::2]-patch[::2,1::2]-patch[1::2,::2])*.5
                estimates.append(float(np.median(np.abs(hh))/.67448975))
    return float(np.clip(np.percentile(estimates,30) if estimates else 1/255,.5/255,60/255))


def process(rgb,amount=35,cuda=True,progress=None,cancel=None,noise_reference=None,region=None):
    if not 0<=amount<=100:raise ValueError(tr('去杂色强度需为 0–100。'))
    if cancel is not None and cancel.is_set():raise InterruptedError(tr('已取消去杂色'))
    h,w=rgb.shape[:2]
    x0,y0,x1,y1=region or (0,0,w,h)
    if not (0<=x0<x1<=w and 0<=y0<y1<=h):raise ValueError(tr('无效预览区域。'))
    if not amount:return rgb[y0:y1,x0:x1].copy(),tr('FFDNet · 强度 0')
    from .large_image import allocate,validate_size
    validate_size(rgb.shape)
    sess=session(cuda);output=allocate((y1-y0,x1-x0,3))
    # FFDNet receptive radius is 24 source pixels. Even tile origins preserve
    # pixel-unshuffle alignment; 32px overlap keeps seams outside copied centers.
    tile,pad=256,32
    ys,xs=range(y0//tile*tile,y1,tile),range(x0//tile*tile,x1,tile)
    total=len(ys)*len(xs);done=0
    reference=noise_level(rgb) if noise_reference is None else float(noise_reference)
    if not np.isfinite(reference) or not 0<=reference<=1:raise ValueError(tr('无效噪声参考。'))
    strength=min(75/255,reference*amount/35)
    sigma=np.full((1,1,1,1),strength,np.float32)
    for y in ys:
        for x in xs:
            if cancel is not None and cancel.is_set():raise InterruptedError(tr('已取消去杂色'))
            ey,ex=min(h,y+tile),min(w,x+tile)
            sy,sx=max(0,y-pad),max(0,x-pad);ty,tx=min(h,ey+pad),min(w,ex+pad)
            patch=rgb[sy:ty,sx:tx]
            patch=np.pad(patch,((0,patch.shape[0]%2),(0,patch.shape[1]%2),(0,0)),mode='edge')
            result=sess.run(None,{'image':patch.transpose(2,0,1)[None].copy(),'sigma':sigma})[0]
            if result.shape!=(1,3,*patch.shape[:2]) or not np.isfinite(result).all():raise ValueError(tr('去杂色模型输出无效。'))
            result=result[0].transpose(1,2,0)
            a,b,c,d=max(x,x0),max(y,y0),min(ex,x1),min(ey,y1)
            output[b-y0:d-y0,a-x0:c-x0]=result[b-sy:d-sy,a-sx:c-sx]
            done+=1
            if progress:progress(done,total)
    return np.clip(output,0,1,out=output),tr('FFDNet · 噪声参考 {v:.1f}/255 · ', v=strength*255)+sess.get_providers()[0]
