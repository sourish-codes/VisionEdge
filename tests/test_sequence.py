import unittest
import numpy as np
import torch
from visionedge.sequence import HEIGHT,WIDTH,segment_number,recognize_number
from visionedge.sequence_benchmark import edit_distance

class SequenceTests(unittest.TestCase):
    def sample(self):
        canvas=np.zeros((HEIGHT,WIDTH),dtype=np.uint8)
        canvas[10:62,12:18]=255
        canvas[12:60,52:58]=255
        canvas[14:58,91:97]=255
        return canvas
    def test_segmentation_order(self):
        segs=segment_number(self.sample())
        self.assertEqual([s.left for s in segs],[12,52,91])
        self.assertEqual(len(segs),3)
    def test_blank(self):
        with self.assertRaises(ValueError):segment_number(np.zeros((HEIGHT,WIDTH)))
    def test_bad_shape(self):
        with self.assertRaises(ValueError):segment_number(np.zeros((28,28)))
    def test_leading_zero(self):
        class Model:
            def __call__(self,batch):
                self.shape=tuple(batch.shape)
                scores=torch.zeros((3,10));scores[0,0]=8;scores[1,1]=8;scores[2,7]=8
                return scores
        model=Model()
        result=recognize_number(model,self.sample())
        self.assertEqual(result["number"],"017")
        self.assertEqual(model.shape,(3,1,28,28))
        self.assertEqual(len(result["digits"]),3)
    def test_isolated_noise(self):
        canvas=self.sample();canvas[3,180]=255
        self.assertEqual(len(segment_number(canvas)),3)
    def test_edit_distance(self):
        self.assertEqual(edit_distance("123","13"),1)
        self.assertEqual(edit_distance("123","123"),0)
        self.assertEqual(edit_distance("012","1124"),2)

if __name__=="__main__":unittest.main()
