from __future__ import annotations
from math import ceil

from typing import Tuple, List
from itertools import product

from numpy import ones_like # to compute all indices of a view.


from microtorch import autograd
from microtorch.storage import Storage
from microtorch.kernels import cpu  # for kernel calls. Later will just import BACKEND[device] to do that automatically.

from microtorch.autograd import record # to register operations
from microtorch import autograd

from microtorch.utils.errors import MicrotorchError
from microtorch.utils.colors import Colors, color


# Method naming convention
# 'method_' modifies the tensor in place (e.g. fill_, copy_)
# 'method'  returns a new tensor and doesn't modify the current one. 
#   It is either:
#    - a view, which shares the same storage, so writing to it also changes the original
#      (e.g. transpose, permute, expand, squeeze, unsqueeze, t[...], etc..)
#    - a copy, with its own storage (e.g. clone, +, etc..)
# contiguous and reshape only copy when they have to.

#########################################
#           Main Tensor Class           #
#########################################
class Tensor:
    def __init__(self, data: Storage, shape: Tuple[int,...], stride: Tuple[int,...], offset, device = "cpu", requires_grad: bool = False, grad = None, grad_fn = None):
        """No defaults as a new view / tensor should always specify the views"""
        self.data: Storage = data      # data already in storage form

        self.shape = shape
        self.stride = stride 
        self.offset = offset
        
        self.device = device
        
        # for autograd
        self.requires_grad = requires_grad
        self.grad = grad
        self.grad_fn = grad_fn

    # Visualise
    def __str__(self) -> str: # can be improved, currently shows the full memory but dooesn't distinguish fitered out data from offset and strides.
        return color(f"Tensor(", Colors.BLUE) + color(f"{self.tolist()},", Colors.ORANGE) + color(f"shape={self.shape})", Colors.GREEN)

    def __repr__(self) -> str:
        return self.__str__()

    # change / acccess data
    def __getitem__(self, indices) -> Tensor:
        if not isinstance(indices, tuple): # enforce we have tuples of indices
            indices = (indices,)

        if len(indices) > len(self.shape): # too many indices accessed
            raise MicrotorchError(f"Too many indices for tensor of dimension {len(self.shape)}")

        indices = indices + (slice(None,),) * (len(self.shape) - len(indices))

        new_offset = self.offset
        new_shape = []
        new_stride = []

        for dim, strid, idx in zip(self.shape, self.stride, indices):
            if isinstance(idx, int) and not isinstance(idx, bool): # bool also count as int, so filter here
                if idx < 0:
                    idx += dim # loop back, then do the check
                if not (0 <= idx < dim):
                    raise MicrotorchError(f"Index out of range for dimension {dim}.")
                # else, fallthrough
                new_offset +=  idx * strid
                # we don't increase the stride or the shape lists since we won't us that dim.

            elif isinstance(idx, slice):
                start, stop, step = idx.indices(dim)
                l = len(range(start, stop, step)) # how many elements in that dimension

                new_offset += start * strid
                new_shape.append(l)
                new_stride.append(strid * step) # the step will be how many elem in that axis we skip, which is multiplicative with the old offset.

            else:
                raise MicrotorchError("Invalid type for index access.", None)

        return Tensor(self.data, tuple(new_shape), tuple(new_stride), new_offset, self.device)

    def __setitem__(self, indices, value) -> None:
        # since self[indices] returns a view, we can edit those values to edit our tensor
        view = self[indices]
        if isinstance(value, Tensor):
            view.copy_(value)
        else:
            view.fill_(value)

    def __len__(self) -> int:
        """Size of the first dimension."""
        if not self.shape:
            raise MicrotorchError("A 0 dim tensor has no length.")
        return self.shape[0]
    
    def __iter__(self): # iterate over rows
        return (self[i] for i in range(len(self)))

    #######################
    #       Positons      #
    #######################
    def _positions(self): # helper that gives all indices of the view. A better name could be useful.
        for idx in product(*(range(dim) for dim in self.shape)):
            yield self.offset + sum(i * s for i, s in zip(idx, self.stride))

    def tolist(self) -> List: # return the values of the view.
        if not self.shape:
            return self.data[self.offset]
        return [row.tolist() for row in self]
    

    def item(self) -> float:
        assert get_size_from_shape(self.shape) == 1, "Cannot get item from non scalar tensor"
        return self.data[self.offset]
    
    #####################
    #     copy data     #
    #####################
    def clone(self) -> Tensor:
        """Copy the elements of the view into a new storage, rows first"""
        out = zeros_like(self)
        for i, idx in enumerate(self._positions()):
            out.data[i] = self.data[idx]
        return out

    def is_contiguous(self) -> bool:
        """True if the view is its whole storage, rows first, which is important for kernel access for later."""
        return  self.offset == 0 \
            and self.stride == get_stride_from_shape(self.shape) \
            and self.data.size == get_size_from_shape(self.shape)

    def contiguous(self) -> Tensor:
        """Returns a contiguous copy of the view"""
        return self if self.is_contiguous() else self.clone()

    ###################################
    #         Writing in Place        #
    ###################################
    def fill_(self, value: float) -> Tensor:
        """Fill the tensor with the specified value in place"""
        if self.is_contiguous(): # speed up, avoid python loop
            self.data.fill_(value)
            return self
        # else
        for idx in self._positions():  # Let's KISS: Keep It Simple Stupid
            self.data[idx] = value
        return self

    def copy_(self, other: Tensor) -> Tensor:
        """Copy the values of other into self, expanding other if needed."""
        if self.shape != other.shape:
            other = other.expand(self.shape)
        new_vals = [other.data[jdx] for jdx in other._positions()]
        for idx, val in zip(self._positions(), new_vals):
            self.data[idx] = val
        return self


    ###################################
    #      Change views / shapes      #
    ###################################
    def view(self, shape, stride) -> Tensor:
        new_shape = tuple(shape) # perhaps I should add shape and stride validaton, but keep it simple here
        new_stride = tuple(stride)
        return Tensor(self.data, new_shape, new_stride, self.offset, self.device) # , self.requires_grad, self.grad, self.grad)
    
    def transpose(self) -> Tensor:  # returns a new view with reversed dims
        new_shape = reversed(self.shape)
        new_stride = reversed(self.stride)
        out = self.view(new_shape, new_stride)
        return record(out, [self], lambda g,x: (g.transpose(),))

    def permute(self, dims) -> Tensor:
        """Exchange the dimensions """
        assert sorted(dims) == list(range(len(self.shape))), "Dims  must indeed be a permutation of the dimensions"
        new_shape = (self.shape[d] for d in dims)
        new_stride = (self.stride[d] for d in dims)
        out = self.view(new_shape, new_stride)
        inverse = [dims.index(i) for i in range(len(dims))]
        return record(out, [self], lambda g, x: (g.permute(inverse),))

    def unsqueeze(self, dim) -> Tensor:
        """Add a dimension of size 1 as the index dim.
        Example: (2, 3, 4), 2 -> (2, 3, 1, 4)
        """
        dim = range(len(self.shape) + 1)[dim] # make sure -1 is the last dim of the new tensor.
        # unsqueezing means we just dont have a stride for that new dim
        new_shape = self.shape[:dim] + (1,) + self.shape[dim:]
        new_stride = self.stride[:dim] + (0,) + self.stride[dim:]
        out = self.view(new_shape, new_stride)
        return record(out, [self], lambda g, x: (g.reshape(x.shape),))
        
    def squeeze(self, dim=None) -> Tensor:
        """Drop dimensions of size 1, all of them or only dim.
        Example: (1, 2, 1) -> (2,)
        """
        if dim is not None:
            dim = range(len(self.shape))[dim] # ensures dim is the one for the new tensor.
        dims_to_keep = [i for i, d in enumerate(self.shape) if d != 1 or dim not in (None, i)]

        new_shape = [self.shape[d] for d in dims_to_keep]
        new_stride = [self.stride[d] for d in dims_to_keep]
        out = self.view(new_shape, new_stride)
        return record(out, [self], lambda g, x: (g.reshape(x.shape),))

    def expand(self, shape) -> Tensor:
        """Expand tensor to new shape by repeating dimensions of size 1, without doing copies but working with strides"""
        m = len(shape) - len(self.shape)    
        assert m >= 0, f"Cannot expand tensor to lower dimension: {len(shape)} vs {len(self.shape)}"

        curr_shape = (1, ) * m + self.shape # add left padding with empty dims
        curr_stride = (0,) * m + self.stride # add left padding with 0 stride

        new_stride = []
        for curr_s, curr_strid, s in zip(curr_shape, curr_stride, shape):
            if curr_s == s:
                new_stride.append(curr_strid) # keep same stride as before
            elif curr_s == 1: # if dim is 1, no stride
                new_stride.append(0)
            else:
                raise MicrotorchError(f"Cannot expand tensor of shape {self.shape} to shape {shape}")
            
        def sum_to(t, shape): # not used outside of here
            """Undo an expand: sum t back to shape. Example: (4, 3) -> (4, 1) or (3,)"""
            while len(t.shape) > len(shape): # undo the left padding
                t = t.sum(0)
            for i, d in enumerate(shape):
                if d == 1 and t.shape[i] != 1: # undo the repetition
                    t = t.sum(i, keepdim=True)
            return t

        out = self.view(shape, new_stride)
        return record(out, [self], lambda g, x: (sum_to(g, x.shape),))


    def reshape(self, shape) -> Tensor:
        """Same elements for the Tensor just reshaped according to the new shape."""
        size = get_size_from_shape(self.shape)
        # might have a -1 in new shape to fill up the rest
        if -1 in shape: # must find how to pad
            other_size = get_size_from_shape([d for d in shape if d!=-1])
            if other_size != 0: # that is we did get the right shape
                shape = tuple(d if d!=-1 else size // other_size for d in shape) # replace -1 entry with the target shape
        # must check shapes are compatible
        assert size == get_size_from_shape(shape), "New shape must have same size as current shape."
        assert all(s >= 0 for s in shape), "All target dimensions must be non negative."
        
        out = Tensor(self.contiguous().data, tuple(shape), get_stride_from_shape(shape), 0, self.device)
        return record(out, [self], lambda g, x: (g.reshape(x.shape),))


    ###################################
    #      Operations on Tensors      #
    ###################################
    
    def _binary(self, other, kernel, backward_fn):
        if isinstance(other, (int, float)): # turn values into tensors so we can do t + 3
            other = zeros_like(self).fill_(other)
        assert (self.device == other.device), "Both tensors must be on the same device for this operation" # check device after conversion

        shape = broadcast_shape(self.shape, other.shape)
        x = self.expand(shape)
        y = other.expand(shape)

        out = zeros(shape, device=self.device)
        kernel(x.contiguous().data, y.contiguous().data, out.data)

        return record(out, [x, y], backward_fn)

    def __add__(self, other: Tensor): # self + other, z = x + y -> dz/dx = 1, dz/dy = 1
        return self._binary(other, cpu.add, lambda g, x, y: (g, g))

    def __mul__(self, other): # self * other, z = x * y -> dz/dx = y, dz/dy = x
        return self._binary(other, cpu.mul, lambda g, x, y: (g * y, g * x))

    def __truediv__(self, other): # self / other, z = x / y -> dz/dx = 1/y, dz/dy = -x/(y*y)
        return self._binary(other, cpu.div, lambda g, x, y: (g / y, - g * x / (y*y)))
    
    ## basic dundermethods
    def __radd__(self, other): # other + self
        return self + other
    
    def __rmul__(self, other): # other * self
        return self * other
    
    def __neg__(self): # -self
        return (-1) * self

    def __sub__(self, other): # self - other
        return self + (-other)

    def __rsub__(self, other): # other - self
        return other + (-self)
    
    def __iadd__(self, other): # self += other
        return self.copy_(self + other)

    def __isub__(self, other): # self -= other
        return self.copy_(self - other)

    def __imul__(self, other): # self *= other
        return self.copy_(self * other)
    
    # careful herem must first convert other to tensor and cant just call binary through truediv.
    def __rtruediv__(self, other):
        if isinstance(other, (int, float)): # turn values into tensors so we can do t + 3
            other = zeros_like(self).fill_(other)
        return other / self
    
    def __itruediv__(self, other):
        return self.copy_(self / other)

    
    def sum(self, dim=None, keepdim: bool = False):
        """
        From https://docs.pytorch.org/docs/2.16/generated/torch.sum.html#torch.sum
        Sum over one dimension, or over all of them if dim is None. 
        With keepdim=True, the summed dimension stays, with size 1."
        TODO: Implement it for lists of dims
        """
        if dim is None: # sum over all the tensor
            inp = self.reshape((-1,))
        else:
            dim = range(len(self.shape))[dim]
            inp = self.permute([i for i in range(len(self.shape)) if i!=dim] + [dim])
        last_dim = inp.shape[-1] # number of values to sum over, which is size of dim basically.
    
        out = zeros(inp.shape[:-1], device=self.device) #
        cpu.sum(inp.contiguous().data, out.data, last_dim)
        
        new_shape = tuple(1 if dim is None or i == dim else d for i, d in enumerate(self.shape))
        if keepdim:
            out = out.reshape(new_shape)
            
        return record(out, [self], lambda g, x: (g.reshape(new_shape).expand(x.shape),))

    def mean(self, dim=None, keepdim: bool = False):
        # TODO: Implement it for lists of dims, which is done when sum is done.
        out = self.sum(dim, keepdim)
        N = get_size_from_shape(self.shape) if dim is None else self.shape[dim]
        return out * (1/N)

    def __matmul__(self, other: Tensor): # A @ B
        assert (self.device == other.device), "Both tensors must be on the same device to be matrix-multiplied"
        
        lbool = rbool = False # check if we converted input to vectors
        if len(self.shape) == 1: # turn into a row vector
            lbool = True
            self = self.unsqueeze(0)
            
        if len(other.shape) == 1: # turn into a column vector
            rbool = True
            other = other.unsqueeze(1)
        
        assert (len(self.shape) == 2) and (len(other.shape) == 2) and (self.shape[1] == other.shape[0]), "Input tensors have incopatible dimensions."

        left, mid, right = self.shape[0], self.shape[1], other.shape[1]

        out = zeros((left, right), device=self.device)

        arg1 = self.contiguous()  # need inputs contiguous for kernel calls
        arg2 = other.contiguous() # need inputs contiguous for kernel calls
        cpu.matmul(arg1.data, arg2.data, out.data, left, mid, right)
        
        out = record(out, [self, other], lambda g, x, y: (g @ y.transpose(), x.transpose() @ g)) # record gradient

        if rbool:
            out = out.squeeze(1)
        if lbool:
            out = out.squeeze(0)

        return out
    
    def backward(self):
        if get_size_from_shape(self.shape) != 1:
            raise MicrotorchError("backward() needs a tensor with a single element.")
        autograd.backward(self, ones_like(self))


def tensor(data, device = "cpu", requires_grad=False, grad=None, grad_fn = None) -> Tensor:
    if hasattr(data, "tolist"): # numpy arrays, PyTorch, our Tensor class. lists and tuple fall through and work.
        data = data.tolist()
    shape = get_shape(data)
    stride = get_stride_from_shape(shape)
    offset: int = 0

    flattened_data = flatten(data)
    data = Storage(get_size_from_shape(shape), device=device)
    data.buffer[:] = flattened_data[:] # might not be necessary

    return Tensor(data, shape, stride, offset, device, requires_grad, grad, grad_fn)

###########################################################
# Helpers to compute shape, size, stride and flatten arrays
###########################################################

def get_shape(data): # compute the shape of data
    if not isinstance(data, (list, tuple)):
        return ()
    if not data:
        return (0,)
    
    shapes = {get_shape(x) for x in data} # check recursively if the shape is respected for all subarrays, i.e. the tree is balanced.
    if len(shapes) > 1:
        raise MicrotorchError("Uneven lists: all sublists must have the same shape.")
    return (len(data),) + shapes.pop()


def get_size_from_shape(shape):
    out = 1
    for s in shape:
        out *= s
    return out

def get_stride_from_shape(shape):
    """
    Size: (D, H, W)
    Stride: (H * W, W, 1)
    """
    if len(shape) == 0:
        return ()
    out = [1]
    for s in tuple(reversed(shape[1:])): # wrap in tuple of generator is fully expanded.
        out.append(out[-1] * s)
    return tuple(reversed(out))

def flatten(data):
    if isinstance(data, (list, tuple)):
        out = []
        for s in data:
            out += flatten(s)
        return out
    else: # not a tuple or list, so data is a float, base case
        return [data]

def broadcast_shape(shape1, shape2):
    """
    Common shape of two tensors, comparing sizes from the right.
    Align everything to the right, then pad left with 1 for the shorter tensor, then dimension 1 inflated to the dimension of the other tensor.
    Example: (4, 1), (3,) -> (4, 3)
    """
    n = max(len(shape1), len(shape2))
    padded1 = (1,) * (n - len(shape1)) + shape1 # fill the shorter one with 1s on the left
    padded2 = (1,) * (n - len(shape2)) + shape2

    out = []
    for d1, d2 in zip(padded1, padded2):
        if d1 == d2 or d2 == 1:
            out.append(d1)
        elif d1 == 1: # d2 != 1
            out.append(d2)
        else:
            raise MicrotorchError(f"Cannot broadcast shapes {shape1} and {shape2}")
    return tuple(out)


#####################
# Common constructors
#####################

def zeros(shape=(1,), device="cpu"): #, requires_grad: bool= False, grad = None, grad_fn = None):
    data = Storage(get_size_from_shape(shape), device)
    return Tensor(data, tuple(shape), get_stride_from_shape(shape), 0, device) #, requires_grad, grad, grad_fn)

def ones(shape, device="cpu"): # , requires_grad: bool= False, grad = None, grad_fn = None):
    data = Storage(get_size_from_shape(shape), device)
    data.fill_(1.0)
    return Tensor(data, tuple(shape), get_stride_from_shape(shape), 0, device) # , requires_grad, grad, grad_fn)

def zeros_like(t):
    return zeros(t.shape, device=t.device) # , requires_grad=t.require_grad, grad=t.grad, grad_fn=t.grad_fn)

def ones_like(t):
    return ones(t.shape, device=t.device) # , requires_grad=t.require_grad, grad=t.grad, grad_fn=t.grad_fn)

def arange(start, end=None, step=1, device="cpu"): # , requires_grad: bool= False, grad = None, grad_fn = None):
    """Values from start to end (not included): arange(3) -> [0, 1, 2], arange(2, 5) -> [2, 3, 4]"""
    if end is None: # only one value given, which is the end
        start, end = 0, start
    n = ceil((end - start) / step)
    assert n >= 0, f"Cannot go from {start} to {end} with step {step}"

    t = zeros((n,), device) # , requires_grad, grad, grad_fn)
    t.data[:] = [start + i * step for i in range(n)]
    return t