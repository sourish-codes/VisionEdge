import unittest,torch
from visionedge.model import DigitCNN
from visionedge.explain import explain_digit
class ExplainTests(unittest.TestCase):
    def test_shape(self):
        model=DigitCNN().eval();before={k:v.clone() for k,v in model.state_dict().items()}
        result=explain_digit(model,torch.rand(1,1,28,28))
        self.assertEqual(len(result["heatmap"]),784);self.assertTrue(all(0<=v<=1 for v in result["heatmap"]))
        self.assertTrue(all(torch.equal(before[k],v) for k,v in model.state_dict().items()))
        self.assertTrue(0<=result["digit"]<=9)
    def test_invalid_shape(self):
        with self.assertRaises(ValueError):explain_digit(DigitCNN().eval(),torch.zeros(1,1,10,10))
