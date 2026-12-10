import torch

def reshape_matrix(a, new_shape) -> torch.Tensor:
    """
    Reshape a 2D matrix `a` to shape `new_shape` using PyTorch.
    Inputs can be Python lists, NumPy arrays, or torch Tensors.
    Returns a tensor of shape `new_shape`, or an empty tensor (`torch.tensor([])`)
    if the number of elements does not match.
    """
    # Your implementation here
    shape=a.size()
    num=1
    new_num=1
    for d in shape:
        num*=d 
    for d in new_shape:
        new_num*=d 
    if new_num!=num:
        return torch.tensor([])
    return a.reshape(new_shape)

