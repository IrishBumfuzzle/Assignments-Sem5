import torch

a = torch.tensor([1.0, 2.0, 3.0])   # shape (3,)
B = torch.randn(4, 3)               # shape (4, 3): 4 rows of 3 random numbers
print(B.shape)                      # torch.Size([4, 3])

C = B * a        # broadcasting: a is stretched across all 4 rows -> (4, 3)
d = B @ a        # matrix multiply: (4,3) @ (3,) -> (4,)

w = torch.tensor(2.0, requires_grad=True)
loss = (w * 3 - 9) ** 2     # loss as a function of w
loss.backward()
print(w.grad)               # d(loss)/dw at w=2

