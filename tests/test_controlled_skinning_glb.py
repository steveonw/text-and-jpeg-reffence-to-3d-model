"""Synthetic-only tests for direct skin GLB append and independent readback."""
import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parent), str(_Path(__file__).resolve().parents[1]/'kit')]  # run alone or via discover
import copy
import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np
from controlled_skinning_glb import export_skin, read_rigid_mesh, validate_skin


def raw_write(path, d, payload):
    doc = json.dumps(d, separators=(',', ':')).encode()
    doc += b' ' * (-len(doc) % 4)
    payload = bytes(payload) + b'\0' * (-len(payload) % 4)
    path.write_bytes(struct.pack('<4sII', b'glTF', 2, 28+len(doc)+len(payload)) +
                     struct.pack('<I4s', len(doc), b'JSON') + doc +
                     struct.pack('<I4s', len(payload), b'BIN\0') + payload)


def raw_read(path):
    data = path.read_bytes()
    n = struct.unpack_from('<I', data, 12)[0]
    return json.loads(data[20:20+n]), data[28+n:]


def raw_accessor(d, binary, i, dtype, width):
    a = d['accessors'][i]
    v = d['bufferViews'][a['bufferView']]
    return np.frombuffer(binary, dtype=dtype, count=a['count']*width,
                         offset=v.get('byteOffset', 0)+a.get('byteOffset',0)).reshape(-1,width)


def fixture(path):
    pos = np.array([[.0,.0,.5],[1.,.0,.5],[1.,1.,.5],[.0,1.,.5]], dtype='<f4')
    faces = np.array([[0,1,2],[0,2,3]], dtype='u1')
    normals = np.tile(np.array([0,0,1], dtype='<f4'), (4,1))
    colors = np.array([[255,10,20,255],[30,255,40,255],[50,60,255,255],[255,255,255,255]], dtype='u1')
    # Intentionally preserve a nontrivial alignment gap and end-of-BIN padding.
    payload = bytearray(faces.tobytes()+b'\x17\x35'+pos.tobytes()+normals.tobytes()+colors.tobytes()+b'\x7f')
    d = {'asset': {'version': '2.0', 'extras': {'fixture': 'synthetic'}},
         'scene': 0, 'scenes': [{'nodes': [0], 'name': 'fixture'}],
         'nodes': [{'mesh': 0, 'name': 'rigid'}],
         'meshes': [{'name': 'fixture', 'primitives': [{'indices':0, 'mode':4,
                      'attributes':{'POSITION':1,'NORMAL':2,'COLOR_0':3}}]}],
         'buffers': [{'byteLength': len(payload)}],
         'bufferViews': [{'buffer':0,'byteOffset':0,'byteLength':6,'target':34963},
                         {'buffer':0,'byteOffset':8,'byteLength':48,'target':34962},
                         {'buffer':0,'byteOffset':56,'byteLength':48,'target':34962},
                         {'buffer':0,'byteOffset':104,'byteLength':16,'target':34962}],
         'accessors': [{'bufferView':0,'componentType':5121,'count':6,'type':'SCALAR','min':[0],'max':[3]},
                       {'bufferView':1,'componentType':5126,'count':4,'type':'VEC3','min':[0,0,.5],'max':[1,1,.5]},
                       {'bufferView':2,'componentType':5126,'count':4,'type':'VEC3'},
                       {'bufferView':3,'componentType':5121,'normalized':True,'count':4,'type':'VEC4'}]}
    raw_write(path, d, payload)
    return d, pos, faces


class ControlledGLB(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root/'rigid.glb'
        self.doc, self.p, self.f = fixture(self.source)
        self.output = self.root/'skin.glb'
        self.names = ['base','middle','end','side']
        self.centers = np.array([[.2,.3,.5],[.8,.3,.5],[.8,.8,.5],[.4,1.,.5]])
        self.parents = [-1,0,1,0]
        self.weights = np.array([[2,0,0,0],[1,3,0,0],[0,0,10,10],[1,2,3,4.]])
        q = np.zeros((3,4,4)); q[:,:,3] = 1
        q[1,1] = [0,0,-1,-1]  # scaled and opposite hemisphere
        q[2,1] = [0,0,1,0]
        self.clips = {'wave': ([0,.5,1], q), 'still': ([0],q[:1])}

    def export(self, **overrides):
        args = dict(source_path=self.source, output_path=self.output, joint_names=self.names,
                    joints=self.centers, parents=self.parents, weights=self.weights, clips=self.clips)
        args.update(overrides)
        return export_skin(**args)

    def test_roundtrip_and_original_data(self):
        before = self.source.read_bytes()
        source, original = raw_read(self.source)
        p, f = read_rigid_mesh(self.source)
        np.testing.assert_array_equal(p,self.p); np.testing.assert_array_equal(f,self.f)
        meta = self.export()
        self.assertEqual(before, self.source.read_bytes())
        d, binary = raw_read(self.output)
        self.assertEqual(binary[:len(original)], original)
        self.assertTrue(meta['source_bin_prefix_preserved'])
        self.assertEqual(meta['original_bin_bytes'],len(original))
        self.assertEqual(d['accessors'][:4],source['accessors'])
        self.assertEqual(d['bufferViews'][:4],source['bufferViews'])
        primitive = copy.deepcopy(d['meshes'][0]['primitives'][0])
        del primitive['attributes']['JOINTS_0']; del primitive['attributes']['WEIGHTS_0']
        self.assertEqual(primitive,source['meshes'][0]['primitives'][0])
        self.assertEqual(d['asset'],source['asset'])
        self.assertEqual(d['scenes'][0]['nodes'],[0,1])
        self.assertEqual(d['nodes'][0],dict(source['nodes'][0],skin=0))
        self.assertEqual(meta['vertices'],4); self.assertEqual(meta['faces'],2)
        self.assertEqual(meta['joint_count'],4); self.assertEqual(meta['parents'],self.parents)
        self.assertEqual(meta['max_nonzero_influences'],4)
        self.assertLess(meta['max_bind_error'],1e-6)
        self.assertLess(meta['max_weight_sum_error'],1e-6)
        np.testing.assert_allclose(meta['rest_joint_centers'], self.centers)
        self.assertEqual(validate_skin(self.output)['sha256'],meta['sha256'])

    def test_raw_joint_hierarchy_matrix_slots_and_clips(self):
        meta = self.export()
        d,b = raw_read(self.output)
        nodes = d['nodes']; skin = d['skins'][0]
        self.assertEqual(skin['joints'],[1,2,3,4]); self.assertEqual(skin['skeleton'],1)
        self.assertEqual(nodes[1]['children'],[2,4]);self.assertEqual(nodes[2]['children'],[3])
        self.assertNotIn('children',nodes[3]); self.assertNotIn('children',nodes[4])
        for i,p in enumerate(self.parents):
            expected = self.centers[i] if p<0 else self.centers[i]-self.centers[p]
            np.testing.assert_array_equal(nodes[i+1]['translation'],expected)
        matrix = raw_accessor(d,b,skin['inverseBindMatrices'],'<f4',16)
        # Column-major translation lives in the 13th, 14th, 15th scalars.
        np.testing.assert_allclose(matrix[:,12:15],-self.centers,rtol=1e-7)
        for row, center in zip(matrix,self.centers):
            expected = np.eye(4); expected[:3,3] = -center
            np.testing.assert_allclose(row.reshape(4,4,order='F'),expected)
        attrs = d['meshes'][0]['primitives'][0]['attributes']
        js = raw_accessor(d,b,attrs['JOINTS_0'],'<u2',4)
        ws = raw_accessor(d,b,attrs['WEIGHTS_0'],'<f4',4)
        self.assertEqual(d['accessors'][attrs['JOINTS_0']]['componentType'],5123)
        self.assertEqual(d['accessors'][attrs['WEIGHTS_0']]['componentType'],5126)
        reconstructed = np.zeros_like(self.weights)
        for i in range(len(js)): np.add.at(reconstructed[i], js[i], ws[i])
        np.testing.assert_allclose(reconstructed,self.weights/self.weights.sum(1,keepdims=True),rtol=1e-7)
        self.assertEqual(meta['clips']['wave']['channels'],4)
        self.assertEqual(meta['clips']['wave']['duration_seconds'],1.)
        self.assertEqual(meta['clips']['still']['frames'],1)
        for animation in d['animations']:
            self.assertEqual(len(animation['channels']),4)
            for i,(sampler,channel) in enumerate(zip(animation['samplers'],animation['channels'])):
                self.assertEqual(channel,{'sampler':i,'target':{'node':i+1,'path':'rotation'}})
                self.assertEqual(sampler['interpolation'],'LINEAR')
                q = raw_accessor(d,b,sampler['output'],'<f4',4)
                self.assertTrue(np.all(np.sum(q[1:]*q[:-1],axis=1)>=0))
                np.testing.assert_allclose(np.linalg.norm(q,axis=1),1.,rtol=1e-7)
                if animation['name']=='wave' and i==1:
                    np.testing.assert_allclose(q[1],[0,0,2**-.5,2**-.5],rtol=1e-7)
        for view in d['bufferViews'][4:]: self.assertEqual(view['byteOffset']%4,0)

    def test_deterministic_and_no_overwrite(self):
        original = self.source.read_bytes()
        a = self.export()
        other = self.root/'other.glb'
        b = self.export(output_path=other)
        self.assertEqual(self.output.read_bytes(),other.read_bytes())
        self.assertEqual(a,b)
        for path in [self.source,self.output]:
            with self.assertRaises(FileExistsError): self.export(output_path=path)
        self.assertEqual(self.source.read_bytes(),original)
        self.assertEqual(validate_skin(self.output)['sha256'],a['sha256'])

    def test_malformed_source(self):
        edits = [
            lambda d:d['nodes'][0].update(translation=[0,1,0]),
            lambda d:d['nodes'][0].update(rotation=[0,0,.7,.7]),
            lambda d:d['nodes'][0].update(scale=[1,2,1]),
            lambda d:d['nodes'][0].update(skin=0),
            lambda d:d.update(skins=[{}]),
            lambda d:d.update(animations=[{}]),
            lambda d:d['meshes'][0]['primitives'][0].update(mode=5),
            lambda d:d['meshes'][0]['primitives'][0]['attributes'].update(JOINTS_0=3),
            lambda d:d['meshes'][0]['primitives'][0].pop('indices'),
            lambda d:d['accessors'][0].update(count=7),
            lambda d:d['accessors'][1].update(sparse={}),
            lambda d:d['bufferViews'][1].update(byteOffset=99999),
            lambda d:d['buffers'][0].update(uri='bad.bin'),
            lambda d:d['nodes'].append({}),
        ]
        _, payload = raw_read(self.source)
        for i, edit in enumerate(edits):
            d=copy.deepcopy(self.doc); edit(d); raw_write(self.source,d,payload)
            with self.subTest(i=i), self.assertRaises(ValueError): self.export()
            self.assertFalse(self.output.exists())
        payload=bytearray(payload); payload[0]=255; raw_write(self.source,self.doc,payload)
        with self.assertRaisesRegex(ValueError,'triangle indices'): self.export()

    def test_malformed_inputs(self):
        q = self.clips['wave'][1]
        bad = [dict(joint_names=['repeat']*4),dict(joints=self.centers[:3]),
               dict(joints=np.full((4,3),np.nan)),dict(parents=[-1,0,3,0]),
               dict(parents=[-1,0,1,-1]),dict(parents=[-1.,0.,1.,0.]),
               dict(weights=np.zeros((4,4))),dict(weights=-self.weights),
               dict(weights=np.ones((4,5))),dict(weights=np.full((4,4),np.inf)),
               dict(joint_names=list('abcde'),joints=np.zeros((5,3)),parents=[-1,0,0,0,0],weights=np.ones((4,5))),
               dict(weights=np.tile([1,1e-100,0,0],(4,1))),
               dict(clips={}),dict(clips={'bad':([0,0,1],q)}),
               dict(clips={'bad':([-1,0,1],q)}),dict(clips={'bad':([1,1+1e-12,2],q)}),
               dict(clips={'bad':([0,1,2],np.zeros_like(q))}),dict(clips={'bad':([0,1,2],q[:,:2])})]
        for i, kw in enumerate(bad):
            with self.subTest(i=i),self.assertRaises(ValueError): self.export(**kw)
            self.assertFalse(self.output.exists())

    def test_reader_catches_corruption(self):
        self.export()
        doc, binary = raw_read(self.output)
        primitive=doc['meshes'][0]['primitives'][0]
        def offset(index):
            a=doc['accessors'][index];v=doc['bufferViews'][a['bufferView']]
            return v.get('byteOffset',0)+a.get('byteOffset',0)
        mutations=[(offset(primitive['indices']),b'\xff'),
                   (offset(primitive['attributes']['JOINTS_0']),struct.pack('<H',65535)),
                   (offset(primitive['attributes']['WEIGHTS_0']),struct.pack('<f',.2)),
                   (offset(doc['skins'][0]['inverseBindMatrices'])+12*4,struct.pack('<f',100)),
                   (offset(doc['skins'][0]['inverseBindMatrices'])+3*4,struct.pack('<f',1)),
                   (offset(doc['animations'][0]['samplers'][0]['input'])+4,struct.pack('<f',0)),
                   (offset(doc['animations'][0]['samplers'][0]['output'])+3*4,struct.pack('<f',-1))]
        broken = self.root/'broken.glb'
        for i,(off,val) in enumerate(mutations):
            b=bytearray(binary);b[off:off+len(val)]=val;raw_write(broken,doc,b)
            with self.subTest(i=i),self.assertRaises(ValueError): validate_skin(broken)
        d=copy.deepcopy(doc);d['nodes'][1]['children'].append(1);raw_write(broken,d,binary)
        with self.assertRaises(ValueError): validate_skin(broken)


if __name__ == '__main__': unittest.main()
