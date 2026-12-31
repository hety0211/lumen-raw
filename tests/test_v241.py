"""Saved source compatibility, Nikon shadow protection, fast culling and AI details."""
import copy
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import threading
from types import SimpleNamespace
import time

import numpy as np
import pytest

from lumen import (ai_dialog, denoise, develop, engine, model, preview_cache,
                   previews, raw_snapshot, session, tone, white_balance)
from lumen.photo_cache import SharedReads
from test_ui import app, window, wait_until


def test_legacy_recipes_do_not_override_a_deliberate_linear_edit():
    state = model.recipe()
    assert engine.decode_mode('a.NEF', None) == 'auto'
    assert engine.decode_mode('a.NEF', state) == 'legacy'
    assert engine.decode_mode('a.jpg', state) == 'auto'
    state['develop']['curve'] = [[0,0],[.05,.17],[1,1]]
    assert engine.decode_mode('a.ARW', state) == 'sensor'
    state['develop']['mode'] = 'camera'
    assert engine.decode_mode('a.ARW', state) == 'sensor'
    state['decode_source'] = 'embedded'
    assert engine.decode_mode('a.ARW', model.validate(state)) == 'embedded'


def test_sensor_copy_keeps_original_snapshots_and_adjustments(tmp_path):
    state = model.recipe()
    state['decode_source'] = 'embedded'
    state['adjustments']['exposure'] = .25
    state['crop'] = [.1,.2,.9,.8]
    versions = [dict(name='a', edits=copy.deepcopy(state))]
    info = dict(raw=True, develop=dict(mode='camera',curve=[[0,0],[.05,.2],[1,1]],chroma=1.2),
                white_balance=dict(camera_kelvin=5400,kelvin=5400))
    new, snaps = model.sensor_copy(state, versions, info)
    file = tmp_path/'raw.lumen'
    model.save_project(file, tmp_path/'a.NEF', new, snaps)
    _,saved,versions2 = model.load_project(file, True)
    for ed in [saved, versions2[0]['edits']]:
        assert ed['decode_source']=='sensor' and ed['develop']['mode']=='camera'
        assert ed['crop']==state['crop'] and ed['adjustments']['exposure']==.25
    assert state==versions[0]['edits'] and state['decode_source']=='embedded'
    assert state['develop']['mode']=='linear' and state['white_balance']['kelvin'] is None


@pytest.mark.parametrize('pattern',['A7M5/full_compressed.ARW','Z50_2/*0061*.NEF','Nikon_Z8_raw_high_efficiency_hight.NEF'])
def test_legacy_vs_native_same_photo_and_cache(tmp_path, monkeypatch, pattern):
    path = next(Path(os.getenv('LUMEN_SAMPLES','samples')).glob(pattern),None)
    if not path or not raw_snapshot.header(path):
        pytest.skip('RAW sample or snapshot decoder absent')
    path=path.resolve()
    cache=preview_cache.PreviewCache(tmp_path/'cache',limit=128)
    monkeypatch.setattr(preview_cache,'_default',cache)
    old,new = tmp_path/'old.lumen',tmp_path/'new.lumen'
    ed=model.recipe()
    ed['adjustments']['exposure']=.25
    model.save_project(old,path,ed)
    try:
        monkeypatch.setenv('LUMEN_RAW23','0')
        baseline, info=cache.load(path)
        assert info.get('embedded')
        monkeypatch.setenv('LUMEN_RAW23','1')
        s=session.Session()
        key=s.open(old)
        rgb,info=s.source(key)
        assert info.get('embedded') and info['can_upgrade_raw']
        np.testing.assert_array_equal(rgb,baseline)
        assert s.edits(key)['decode_source']=='embedded'
        fresh,meta=cache.load(path)
        assert meta['raw'] and meta['raw_decoder']
        upgraded, _ = model.sensor_copy(s.edits(key),[],meta)
        model.save_project(new,path,upgraded)
        hits=cache.hits
        s.open(new)
        assert cache.hits==hits+1
        assert s.source(key)[1]['raw'] and s.edits(key)['decode_source']=='sensor'
        np.testing.assert_array_equal(s.source(key)[0],fresh)
        s.open(old)
        assert s.source(key)[1].get('embedded')
        monkeypatch.setenv('LUMEN_RAW23','0')
        with pytest.raises(ValueError,match='RAW'):
            s.open(new)
        assert s.documents[key]['project']==str(old)
        assert s.source(key)[1].get('embedded')
    finally:
        cache.close()


@pytest.mark.parametrize('stage',['fused','tonal','color'])
@pytest.mark.parametrize('level',[.3,1.,3.])
def test_almost_black_driver_fault_with_local_tone_map(monkeypatch,stage,level):
    state=model.recipe()
    state['develop']=dict(mode='camera',curve=[[0.,0.],[.08,.2],[1.,1.]],chroma=1.2)
    state['adjustments'].update(shadows=30.,highlights=-5.,exposure=.3)
    a=state['adjustments']
    source=np.random.default_rng(13).uniform(.002,.09,(542,61,3)).astype('f')
    spec=tone.spec(state,tone.context(source,a))
    cpu=engine.Backend('cpu')
    gpu=engine.Backend('cpu')
    gpu.use_dml=True
    def render(b):
        if stage=='fused': return b.fused(source,state,spec)
        if stage=='tonal': return b.tonal(source,a,spec)
        return b.color(source,state)
    expected=render(cpu)
    broken=expected.copy()
    broken[518:539,4:27]=level/255
    monkeypatch.setattr(gpu,'_run_graph',lambda *args:broken)
    actual=render(gpu)
    assert 'shadow mismatch' in gpu.warning and not gpu.gpu_version2
    np.testing.assert_allclose(actual,expected,atol=2e-6)


def test_genuine_near_black_keeps_acceleration(monkeypatch):
    ed=model.recipe()
    src=np.full((64,64,3),.0003,dtype='f')
    spec=tone.spec(ed)
    expected=engine.Backend('cpu').fused(src,ed,spec)
    gpu=engine.Backend('cpu')
    gpu.use_dml=True
    monkeypatch.setattr(gpu,'_run_graph',lambda *args:expected)
    np.testing.assert_array_equal(gpu.fused(src,ed,spec),expected)
    assert gpu.gpu_version2 and not gpu.warning


def test_clipped_camera_jpeg_does_not_hide_nef_shadow_steps():
    # A camera preview with blocked shadows and bright midtones.
    a=np.linspace(.001,.09,10000,dtype='f').reshape(100,100,1).repeat(3,2)
    jpeg=np.where(a<.01,0.,.5).astype('f')
    old=develop._curve(a,jpeg)
    current=develop._camera_curve(a,jpeg,Path('camera.NEF'))
    assert current[1][1]>old[1][1]*3 and current[-1]==old[-1]==[1.,1.]
    assert np.all(np.diff(np.array(current)[:,1])>=0)
    assert develop._camera_curve(a,jpeg,Path('camera.ARW'))==old
    ordinary=engine.to_srgb(a)
    assert develop._camera_curve(a,ordinary,'camera.NEF')==develop._curve(a,ordinary)


def test_metadata_cache_copies_invalidates_and_retries(tmp_path,monkeypatch):
    p=tmp_path/'相机 01.ARW'
    p.write_bytes(b'first')
    calls=[]
    def read(path):
        calls.append(path)
        return ({},'retry') if len(calls)==1 else ({'Model':str(len(calls))},'')
    monkeypatch.setattr(white_balance,'_read_tags',read)
    assert white_balance.metadata(p)[1]
    tags,_=white_balance.metadata(p)
    tags['Model']='other'
    assert white_balance.metadata(p)[0]['Model']=='2'
    p.write_bytes(b'another')
    assert white_balance.metadata(p)[0]['Model']=='3'


def test_concurrent_culling_shares_pixels_then_isolates_callers(tmp_path,monkeypatch):
    p=tmp_path/'a.ARW'
    p.write_bytes(b'example')
    cache=preview_cache.PreviewCache(tmp_path/'views',limit=0)
    barrier=threading.Barrier(4)
    calls=[]
    def read(*args):
        calls.append(args)
        time.sleep(.12)
        return np.zeros((20,40,3),np.uint8)
    monkeypatch.setattr(previews,'camera_view',read)
    def get(i):
        barrier.wait(timeout=5)
        return cache.view(p)
    try:
        with ThreadPoolExecutor(4) as pool:
            results=list(pool.map(get,range(4)))
        assert len(calls)==1
        results[0][:]=255
        assert not any(r.any() for r in results[1:])
    finally:
        cache.close()


def test_read_cache_bounds_and_clear():
    reads=SharedReads(5)
    for k in range(10):
        reads.get(k,lambda:b'aa',len)
    assert len(reads.entries)==2 and reads.used==4
    reads.clear()
    assert reads.used==0 and not reads.entries
    with pytest.raises(ValueError):
        reads.get(0,lambda:int('x'),len)
    assert reads.get(0,lambda:b'abc',len)==b'abc'


def test_fast_models_match_image_edges(monkeypatch):
    class Fake:
        def get_inputs(self):
            return [SimpleNamespace(name='image',type='tensor(float)',shape=[1,3,None,None])]
        def get_providers(self):return ['CPUExecutionProvider']
        def run(self,_,inputs):
            x=inputs['image']
            # Depend on the input block origin so a separately cropped pass fails.
            out=x*.75 + x[:,:,:1,:1]*.25
            return [out if 'sigma' in inputs else out.repeat(4,2).repeat(4,3)]
    monkeypatch.setattr(denoise,'session',lambda *args:Fake())
    monkeypatch.setattr(engine.compute,'session',lambda *args:Fake())
    rgb=np.random.default_rng(8).random((277,415,3),dtype='f')
    for scale in (1,2,4):
        def run(region=None):
            if scale==1:return denoise.process(rgb,region=region)[0]
            return engine.onnx_super_resolve(rgb,scale,'fake',False,native_scale=4,region=region)[0]
        whole=run()
        for pt in [(0,0),(.51,.72),(1,1)]:
            box=ai_dialog.preview_rect(415,277,pt)
            x,y,r,b=[i*scale for i in box]
            np.testing.assert_allclose(run(box),whole[y:b,x:r],atol=1e-6)
    assert ai_dialog.preview_rect(16,91,(1,1))==(0,0,16,91)


def test_ai_picker_strength_and_reuse(window,monkeypatch,tmp_path):
    monkeypatch.setenv('LOCALAPPDATA',str(tmp_path))
    calls=[]
    original=engine.load_image
    def count(*args,**kwargs):
        calls.append(args)
        return original(*args,**kwargs)
    monkeypatch.setattr(engine,'load_image',count)
    monkeypatch.setattr(engine.large_image,'available_memory',lambda:2**32)
    monkeypatch.setattr(ai_dialog.compute,'requested_mode',lambda:'cpu')
    regions=[]
    def run(rgb,*args,region=None,**kwargs):
        regions.append(region)
        x,y,r,b=region
        return rgb[y:b,x:r].copy(),'CPUExecutionProvider'
    monkeypatch.setattr(ai_dialog.restoration,'denoise',run)
    d=ai_dialog.EnhancementDialog(window,'denoise')
    d.show()
    try:
        d.amount.setValue(42)
        d.method.setCurrentIndex(1)
        d.amount.setValue(20)
        d.method.setCurrentIndex(0)
        assert d.amount.value()==42 and 'CPU' in d.plan.text()
        for point in ((0,0),(1,1)):
            d.picker.select(*point)
            assert d.after.pixmap().isNull()
            d.start(True)
            wait_until(lambda:not d.busy)
            assert not d.after.pixmap().isNull(),d.status.text()
        assert len(calls)==1 and regions==[(0,0,192,192),(168,48,360,240)]
    finally:d.reject()
    assert d._prepared is None
    d=ai_dialog.EnhancementDialog(window,'denoise')
    assert d.amount.value()==42
    d.method.setCurrentIndex(1)
    assert d.amount.value()==20
    d.reject()
