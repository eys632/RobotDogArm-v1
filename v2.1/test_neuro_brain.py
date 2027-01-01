"""Small artificial graphs exercise numerical and control invariants without downloads."""
import unittest
import numpy as np
from scipy.sparse import csr_matrix
from neuro_brain import Brain, Graph, DELAY, TICKS_PER_BIN, DT_MS, pulse_matrix, select_inputs
from neuro_experiment import decode
from neuro_body import yaw_change
from neuro_observation import measured,centroid_decode
from neuro_calibration import choose


def graph(weight=400):
    mat=csr_matrix(([float(weight)],([0],[1])),shape=(3,3),dtype=np.float32)
    return Graph(np.arange(3),np.array(["a","b","c"]),mat,np.array([1]),[np.array([0])])


def pulse(position=None):
    matrix=np.full((TICKS_PER_BIN,1),-1,dtype=np.int32)
    if position is not None:
        matrix[position,0]=0
    return matrix


class NumericalTests(unittest.TestCase):
    def test_quiet(self):
        b=Brain(graph())
        ts,ids,_=b.advance(pulse())
        self.assertEqual((len(ts),len(ids)),(0,0))
        np.testing.assert_array_equal(b.v,0)

    def test_excitatory_delay_and_blockade(self):
        b=Brain(graph())
        ts,ids,hz=b.advance(pulse(0))
        self.assertEqual(ids.tolist(),[0,1])
        self.assertGreater(ts[1]-ts[0],DELAY)
        self.assertEqual(hz[0],40)
        _,ids,_=Brain(graph(),True).advance(pulse(0))
        self.assertEqual(ids.tolist(),[0])
        _,ids,_=Brain(graph(-400)).advance(pulse(0))
        self.assertEqual(ids.tolist(),[0])

    def test_passive_decay(self):
        b=Brain(graph(0))
        # Single subthreshold conductance impulse at the start of a block.
        b.live[0]=0
        b.nlive=1
        b.touched[0]=True
        b.g[0]=1
        b.advance(pulse())
        t=TICKS_PER_BIN*DT_MS
        self.assertAlmostEqual(b.v[0],(np.exp(-t/20)-np.exp(-t/5))/3,places=12)

    def test_neural_state_crosses_window(self):
        b=Brain(graph())
        a,i,_=b.advance(pulse(TICKS_PER_BIN-20))
        c,j,_=b.advance(pulse())
        self.assertEqual(i.tolist()+j.tolist(),[0,1])
        self.assertTrue(c[0]>TICKS_PER_BIN)
        timed=Brain(graph()).advance(pulse(0))[0]
        np.testing.assert_array_equal(np.r_[a,c],timed+TICKS_PER_BIN-20)

    def test_input_and_output_disjoint(self):
        matrix=csr_matrix(([100.,80.,280.,-5.],([0,1,2,3],[2,3,2,2])),shape=(4,4))
        self.assertEqual([g.tolist() for g in select_inputs(matrix,[2,3])],[[0],[1]])
        self.assertTrue((pulse_matrix([],[],np.random.default_rng(2))==-1).all())

    def test_readout(self):
        np.testing.assert_array_equal(decode(np.zeros(4)),[0,0])
        np.testing.assert_array_equal(decode(np.array([40,40,40,40])),[1,1])
        self.assertLess(np.diff(decode(np.array([40,40,0,40])))[0],0)
        self.assertEqual(yaw_change(-179,179),2)
        self.assertEqual(yaw_change(179,-179),-2)

    def test_classifier_uses_measured_motion(self):
        self.assertEqual(measured(dict(action="right",dyaw_deg=33,path_mm=4)),"left")
        labels=np.array(["forward","left","right","stop"]*2)
        train=np.arange(8)<4
        pred,means=centroid_decode(np.vstack([np.eye(4),np.eye(4)[::-1]]),labels,train)
        np.testing.assert_array_equal(means,np.eye(4))
        self.assertEqual(pred.tolist(),labels[:4][::-1].tolist())

    def test_invalid_calibration(self):
        with self.assertRaises(RuntimeError):
            choose([dict(pattern="x",path_mm=0,dyaw_deg=0,dx_mm=0,dy_mm=0,final_z_mm=1)])


if __name__=="__main__":
    unittest.main()
