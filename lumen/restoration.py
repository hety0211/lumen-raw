"""Photo-oriented NAFNet SIDD and RRDB Real-ESRGAN, with feathered tile assembly."""
from functools import lru_cache
import logging
import os
import sys
import cv2
import numpy as np
from . import ai_models,large_image,compute
from .i18n import tr


@lru_cache(maxsize=2)
def session(kind,cuda=True):
    filename={'super':'realesrgan-x4plus.onnx','denoise':'nafnet-sidd.onnx','drunet':'drunet-color.onnx'}[kind]
    return compute.session(ai_models.path(filename),cuda)


def axis_tiles(length,tile,overlap):
    if length<=tile:return [(0,length,np.ones(length,np.float32))]
    starts=list(range(0,length-tile+1,tile-overlap))
    if starts[-1]+tile<length:starts.append(starts[-1]+tile-overlap)
    result=[]
    for start in starts:
        end=min(length,start+tile);weight=np.ones(end-start,np.float32)
        # Positive raised-cosine windows, normalized after accumulation. Truncated
        # final tiles and irregular image dimensions never leave uncovered pixels.
        n=min(overlap,len(weight));ramp=(.5-.5*np.cos(np.pi*(np.arange(n)+1)/(n+1))).astype(np.float32)
        if start:weight[:n]*=ramp
        if end<length:weight[-n:]*=ramp[::-1]
        result.append((start,end,weight))
    return result


class _RetryMixedModel(RuntimeError):
    pass


@lru_cache(maxsize=2)
def _mixed_session(path):
    return compute.session(path, True)


def _mixed_model(scale, cuda):
    if not cuda or (os.name != 'nt' and sys.platform != 'darwin') or compute.requested_mode() == 'cpu' or os.getenv('LUMEN_SR_FP16') == '0':
        return None
    adapter = compute.preferred_adapter()
    if adapter is None:
        return None
    # Fixed shapes avoid DirectML and Core ML recompiles. A 2x model starts with pixel unshuffle.
    side = 192 if scale == 4 else (512 if adapter[2] >= 6 * 2**30 else 384)
    path = ai_models.ASSETS / 'super' / f'x{scale}hs{side}.onnx'
    return (side, path) if path.is_file() else None


@lru_cache(maxsize=2)
def _nafnet_session(path, accelerated):
    return compute.session(path, accelerated)


def _nafnet_model(accelerated):
    """The fixed Windows graphs have BF16 operands and FP32 arithmetic."""
    if os.name != 'nt' or sys.platform == 'darwin' or os.getenv('LUMEN_NAFNET_BF16') == '0':
        return None
    adapter = compute.preferred_adapter() if accelerated else None
    side = 512 if adapter and adapter[2] >= 6 * 2**30 else 320
    path = ai_models.ASSETS / 'denoise' / f'nafnet-bf16-{side}.onnx'
    return (side, path) if path.is_file() else None


def _coreml_nafnet(accelerated, shape):
    """Reuse one Core ML input shape, including partial edge tiles.

    The DirectML model emulates BF16 with arithmetic that splits the Core ML graph.
    Specialize the standard NAFNet instead, retaining the aligned tile grid.
    """
    if sys.platform != 'darwin' or not accelerated or compute.requested_mode() not in ('auto', 'metal'):
        return None
    adapter = compute.preferred_adapter()
    if not adapter or not ai_models.available('nafnet-sidd.onnx'):
        return None
    side = 512 if max(shape[:2]) > 320 and adapter[2] >= 6 * 2**30 else 320
    return side, ai_models.path('nafnet-sidd.onnx')


def _fixed_tile(rgb, y, x, side, pad, *, nafnet=False):
    h, w = rgb.shape[:2]
    # NAFNet has four stride-2 stages. Keep the final window on their grid
    # and pad only the patch. SR retains its even pixel-unshuffle phase.
    alignment = 16 if nafnet else 2
    sy = min(max(y-pad, 0), max(0, h + (-h)%alignment - side))
    sx = min(max(x-pad, 0), max(0, w + (-w)%alignment - side))
    patch = rgb[sy:sy+side, sx:sx+side]
    dh, dw = side-patch.shape[0], side-patch.shape[1]
    if dh or dw:
        edge = cv2.BORDER_REPLICATE if nafnet else cv2.BORDER_REFLECT_101
        patch = cv2.copyMakeBorder(patch, 0, dh, 0, dw, edge | cv2.BORDER_ISOLATED)
    return sy, sx, patch


def tiled(rgb,kind,scale=1,cuda=True,progress=None,cancel=None,noise=None,region=None,*,mixed=None):
    h,w=rgb.shape[:2]
    rx0,ry0,rx1,ry1=region or (0,0,w,h)
    if not (0<=rx0<rx1<=w and 0<=ry0<ry1<=h):raise ValueError(tr('无效预览区域。'))
    large_image.validate_size(((ry1-ry0)*scale,(rx1-rx0)*scale))
    if cancel is not None and cancel.is_set():raise InterruptedError(tr('已取消 AI 运算'))
    nafnet = mixed is not None and kind == 'denoise'
    if mixed:
        side, path = mixed
        tile, overlap, pad = side-64, 64 if nafnet else 32, 32
        try:
            sess = _nafnet_session(path, cuda) if nafnet else _mixed_session(path)
            sess.get_inputs()  # RemoteSession opens lazily
            if cuda and sess.get_providers()[0] == 'CPUExecutionProvider':
                raise RuntimeError('No GPU session')
        except InterruptedError:
            raise
        except Exception as exc:
            raise _RetryMixedModel from exc
    else:
        sess=session(kind,cuda)
        tile,overlap,pad=(128,32,32) if kind=='super' else (256,64,32)
    # Dimensions that fit in a single NAFNet window need no overlap.
    # Compute the full grid before reducing it to the preview intersection.
    ys=axis_tiles(h,side if nafnet and h<=side else tile,overlap)
    xs=axis_tiles(w,side if nafnet and w<=side else tile,overlap)
    wy=np.zeros(h,np.float32);wx=np.zeros(w,np.float32)
    for start,end,weight in ys:wy[start:end]+=weight
    for start,end,weight in xs:wx[start:end]+=weight
    out=large_image.allocate(((ry1-ry0)*scale,(rx1-rx0)*scale,3),zeros=True)
    ys=[item for item in ys if item[0]<ry1 and item[1]>ry0]
    xs=[item for item in xs if item[0]<rx1 and item[1]>rx0]
    native=scale if mixed else (4 if kind=='super' else 1);done=0;total=len(ys)*len(xs)
    for y,ey,yweight in ys:
        for x,ex,xweight in xs:
            if cancel is not None and cancel.is_set():raise InterruptedError(tr('已取消 AI 运算'))
            if mixed:
                sy, sx, patch = _fixed_tile(rgb, y, x, side, pad, nafnet=nafnet)
            else:
                sy,sx=max(0,y-pad),max(0,x-pad);ty,tx=min(h,ey+pad),min(w,ex+pad)
                patch=rgb[sy:ty,sx:tx]
            inputs={'image':patch.transpose(2,0,1)[None].copy()}
            if kind=='drunet':inputs['sigma']=np.full((1,1,1,1),noise,np.float32)
            try:
                result=sess.run(None,inputs)[0]
                expected=(1,3,patch.shape[0]*native,patch.shape[1]*native)
                if result.shape!=expected or not np.isfinite(result).all():raise ValueError(tr('AI 模型输出无效。'))
                if mixed and (result.dtype != np.float32 or (cuda and sess.get_providers()[0] == 'CPUExecutionProvider')):
                    raise RuntimeError('GPU or FP32 output unavailable')
            except InterruptedError:
                raise
            except Exception as exc:
                if mixed:
                    raise _RetryMixedModel from exc
                raise
            result=result[0].transpose(1,2,0)
            if native!=scale:result=cv2.resize(result,(patch.shape[1]*scale,patch.shape[0]*scale),interpolation=cv2.INTER_AREA)
            iy0,ix0=max(y,ry0),max(x,rx0);iy1,ix1=min(ey,ry1),min(ex,rx1)
            center=result[(iy0-sy)*scale:(iy1-sy)*scale,(ix0-sx)*scale:(ix1-sx)*scale]
            weight=np.repeat(yweight[iy0-y:iy1-y],scale)[:,None]*np.repeat(xweight[ix0-x:ix1-x],scale)[None,:]
            out[(iy0-ry0)*scale:(iy1-ry0)*scale,(ix0-rx0)*scale:(ix1-rx0)*scale]+=center*weight[...,None]
            done+=1
            if progress:progress(done,total)
    wx=np.repeat(wx[rx0:rx1],scale);wy=np.repeat(wy[ry0:ry1],scale)
    for y,block in large_image.strips(out):
        if cancel is not None and cancel.is_set():raise InterruptedError(tr('已取消 AI 运算'))
        block/=wy[y:y+len(block),None,None]*wx[None,:,None]
        np.clip(block,0,1,out=block)
    return out,sess.get_providers()[0]


def super_resolution(rgb,scale=2,cuda=True,progress=None,cancel=None,region=None):
    if scale not in (2,4):raise ValueError(tr('高画质超分支持 2× / 4×。'))
    mixed = _mixed_model(scale, cuda)
    if mixed:
        try:
            out, provider = tiled(rgb, 'super', scale, cuda, progress, cancel, region=region, mixed=mixed)
            return out, f'Real-ESRGAN x{scale}plus · FP16 + FP32 · {provider}'
        except _RetryMixedModel:
            # Retry the whole image. Never mix two networks within a frame.
            logging.getLogger(__name__).warning('Retrying super resolution with x4plus', exc_info=True)
    out,provider=tiled(rgb,'super',scale,cuda,progress,cancel,region=region)
    retry = tr('加速模型不可用，已改用标准模型。') if mixed else ''
    return out,'Real-ESRGAN x4plus · RRDB · '+provider + (' · ' + retry if retry else '')


def denoise(rgb,amount=70,cuda=True,progress=None,cancel=None,noise_reference=None,region=None):
    from .denoise import noise_level
    if not 0<=amount<=100:raise ValueError(tr('去杂色强度需为 0–100。'))
    reference=noise_level(rgb) if noise_reference is None else float(noise_reference)
    if not np.isfinite(reference) or not 0<=reference<=1:raise ValueError(tr('无效噪声参考。'))
    if not amount:
        if cancel is not None and cancel.is_set():raise InterruptedError(tr('已取消 AI 运算'))
        x0,y0,x1,y1=region or (0,0,rgb.shape[1],rgb.shape[0])
        return rgb[y0:y1,x0:x1].copy(),tr('NAFNet SIDD · 强度 0')
    accelerated = cuda and compute.requested_mode() != 'cpu'
    mixed = _nafnet_model(accelerated)
    fixed = mixed or _coreml_nafnet(accelerated, rgb.shape)
    retry = ''
    if fixed:
        try:
            out, provider = tiled(rgb, 'denoise', 1, accelerated, progress, cancel, region=region, mixed=fixed)
        except _RetryMixedModel:
            # Never combine a failed partial pass with a different precision.
            logging.getLogger(__name__).warning('Retrying NAFNet with the standard graph', exc_info=True)
            fixed = mixed = None
            retry = ' · ' + tr('加速模型不可用，已改用标准模型。')
    if fixed is None:
        out, provider = tiled(rgb, 'denoise', 1, cuda, progress, cancel, region=region)
    precision = tr('混合 BF16（FP32 运算）') if mixed else tr('标准精度')
    if region:
        x0,y0,x1,y1=region;rgb=rgb[y0:y1,x0:x1]
    blend=amount/100*float(np.clip(reference*255/2,.1,1))
    for y,block in large_image.strips(out):
        if cancel is not None and cancel.is_set():raise InterruptedError(tr('已取消 AI 运算'))
        block[:]=block*blend+rgb[y:y+len(block)]*(1-blend)
    return out,tr('NAFNet SIDD · 混合 {v:.0f}% · ', v=blend*100)+precision+' · '+provider+retry


def drunet_denoise(rgb,amount=35,cuda=True,progress=None,cancel=None,noise_reference=None,region=None):
    from .denoise import noise_level
    if not 0<=amount<=100:raise ValueError(tr('去杂色强度需为 0–100。'))
    reference=noise_level(rgb) if noise_reference is None else float(noise_reference)
    if not np.isfinite(reference) or not 0<=reference<=1:raise ValueError(tr('无效噪声参考。'))
    if cancel is not None and cancel.is_set():raise InterruptedError(tr('已取消 AI 运算'))
    if not amount:
        x0,y0,x1,y1=region or (0,0,rgb.shape[1],rgb.shape[0])
        return rgb[y0:y1,x0:x1].copy(),tr('DRUNet · 强度 0')
    noise=min(50/255,reference*amount/35)
    out,provider=tiled(rgb,'drunet',1,cuda,progress,cancel,noise,region)
    return out,tr('DRUNet · 噪声参考 {v:.1f}/255 · ', v=noise*255)+provider
