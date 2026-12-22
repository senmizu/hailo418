import json
import unittest
import numpy as np
import zmq
from backend import pack
from server import handle, message

class Protocol(unittest.TestCase):
    def test_roundtrip(self):
        shape = (1,2,3,3)
        def fixture(frame):
            self.assertEqual(frame.shape, shape)
            return pack([[], [[.1,.6,.4,.9,.95]]])
        with zmq.Context() as ctx, ctx.socket(zmq.REP) as rep, ctx.socket(zmq.REQ) as req:
            rep.bind('inproc://test'); req.connect('inproc://test')
            def rpc(parts):
                req.send_multipart(parts)
                rep.send_multipart(handle(rep.recv_multipart(),'camera.hef',shape,fixture))
                return req.recv_multipart()[0]
            for name, expected in [('camera.hef',True),('wrong.hef',False)]:
                ack=json.loads(rpc(message({'model_request':True,'model_name':name})))
                self.assertEqual(ack,{'model_available':expected,'model_loaded':expected})
            blob=rpc(message({'shape':shape,'dtype':'uint8'})+[bytes(18)])
            result=np.frombuffer(blob,np.float32).reshape(20,6)
            np.testing.assert_allclose(result[0],[1,.95,.1,.6,.4,.9]); self.assertFalse(result[1:].any())
    def test_bad_frame(self):
        with self.assertRaises(ValueError):
            handle(message({'shape':[1,2,3,3],'dtype':'uint8'})+[b''], 'x', (1,2,3,3), None)
    def test_top20(self):
        arr=[[0,0,1,1,s/100] for s in range(1,31)]
        np.testing.assert_allclose(pack([arr])[:,1],np.arange(30,10,-1)/100)

if __name__=='__main__': unittest.main()
