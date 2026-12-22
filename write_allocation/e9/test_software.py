"""Software only. No E9 task training or checkpoint access."""
import unittest
import numpy as np
from e9 import data, oracle, measure

class Test(unittest.TestCase):
    def test_reader(self):
        train,test=data.manifests()
        self.assertEqual(oracle.audit(train,test),[data.fingerprint(x) for x in (train,test)])
        for typ in range(3):
            bad=[a.copy() for a in train]
            bad[typ].flat[0]+=1
            with self.assertRaises(ValueError):oracle.audit(bad,test)
    def test_rule(self):
        x,y,extra=data.make([(a,a+1,a+2) for a in range(8)])
        packet=np.full((len(x),8),.5)
        z=np.zeros((17,len(x),32))
        fixed=z.copy()
        for c,mode in enumerate(data.MODES):
            for j,row in enumerate(x.tolist()):
                flip=mode in {'header','cue','other'} or (mode.startswith('bind') and mode.endswith('1'))
                letter=row[5] if not flip else 65-row[5]
                index=row[1:3].index(letter)
                pair=row[7:9] if not mode.startswith('bind') else [extra[j//8,int(mode[4])],extra[j//8,2+int(mode[5])]]
                z[c,j,pair[index] if 36 in row else row[10]]=1
                fixed[c,j,y[j]]=1
        read=lambda a:measure.metrics(x,y,extra,a,packet)
        self.assertEqual(measure.compare(read(z),read(fixed))['decision'],'selective transfer')
        z[10,0]=0
        self.assertEqual(read(z)['joint'].sum(),7)
        z[0]=0
        self.assertEqual(measure.compare(read(z),read(fixed))['decision'],'insufficient native accuracy')
    def test_shapes(self):
        import mlx.core as mx
        mx.set_default_device(mx.cpu)
        from e9.model import build,train_step,step_once,read_batch
        # No task inputs. Test gradient plumbing and fixed-row scoring on unrelated arrays.
        x=np.zeros((64,32),np.int32)
        x[:,5]=34
        x[:,15]=36
        x[:,7:9]=[20,28]
        for adaptive in [True,False]:
            net,opt=build(91987,adaptive,64,4)
            step_once(net,opt,train_step(net,opt),x,np.ones(64,np.int32),.0002)
            z,p=read_batch(net,x,np.full((8,4),4,np.int32))
            self.assertEqual(z.shape,(17,64,32))
            self.assertEqual(p.shape,(64,8))

if __name__=='__main__':
    unittest.main()
