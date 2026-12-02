import torch

from L09_iou_nms import box_iou, nms


def test_L09_iou_nms():
    a = torch.tensor([[0.0, 0, 2, 2], [1, 1, 3, 3]])
    b = torch.tensor([[0.0, 0, 2, 2], [2, 2, 4, 4], [10, 10, 11, 11]])
    iou = box_iou(a, b)
    assert iou.shape == (2, 3)
    assert torch.allclose(iou, torch.tensor([[1.0, 0.0, 0.0], [1 / 7, 1 / 7, 0.0]]), atol=1e-6)
    boxes = torch.tensor([[0.0, 0, 10, 10], [1, 1, 11, 11], [20, 20, 30, 30], [0, 0, 9, 10]])
    scores = torch.tensor([0.9, 0.8, 0.7, 0.95])
    assert nms(boxes, scores, 0.5) == [3, 2]
    assert nms(boxes, scores, 0.95) == [3, 0, 1, 2]
