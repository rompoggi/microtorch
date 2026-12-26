# Implementation of the main storage mechanism. Reuse the ideas from
# https://docs.pytorch.org/docs/2.15/storage.html

import ctypes
from .utils.colors import Colors, color


class Storage:
    def __init__(self, size, device="cpu") -> None:
        self.size = size
        if device != "cpu":
            print(color('Warning: we currently only support cpu but you gave ', Colors.YELLOW), color(f"device = {device}", Colors.GREEN))
            device = "cpu"
        self.device = device
        self.buffer = (ctypes.c_float * size)() # create array of size with un-initialized memory

    def __str__(self) -> str:
        # return color("Storage(", Colors.BLUE) + color(f"size={self.size},", Colors.BRIGHT_CYAN) + color(f"buffer={','.join(str(self.buffer[i]) for i in range(self.size))})", Colors.YELLOW)
        return color("Storage(", Colors.BLUE) + color(f"size={self.size}, ", Colors.BRIGHT_CYAN) + color(f"buffer={self[:]})", Colors.ORANGE)

    def __getitem__(self, key):
        # assert 0 <= key < self.size # wouldnt work for slices
        return self.buffer[key]
    
    def __setitem__(self, key, value): # buffer implementation of setitem deletes the object stored at old key.
        self.buffer[key] = value
    
    def __len__(self):
        return len(self.buffer)
    
    def memset(self, value: float):
        """Set the value to all adresses in the buffer"""
        for i in range(self.size):
            self[i] = value

"""
Below is a more advanced Storage class with type management. For now, let's restrict to float only.
"""

# from microtorch.utils.errors import MicrotorchError


# DTYPES = {"int", "short", "float", "double", "long", "bool"} # which dtypes are supported

# Shape: tuple of positive int.
# Stride: same shape as Shape tuple, and each entry has to be divisor of shape.
#
#
#

# class Storage:
#     def __init__(self, shape=(1), dtype="float", stride=(1), offset: int=0, device="cpu") -> None:

#         assert type(shape) in (int, tuple), "Shape parameter must be an int or a tuple."
#         if type(shape) == int:
#             shape = tuple(shape)

#         assert type(stride) in (int, tuple), "Stride parameter must be an int or a tuple."
#         if type(stride) == int:
#             stride = tuple(stride)
#         assert len(stride) == len(shape) and all(shp % srd == 0 for shp,srd in zip(shape, stride)), "Stride must divide shape along each direction."

#         # checks for types
#         if dtype not in DTYPES:
#             raise MicrotorchError(f"Unsupported data type: {dtype}. Must be in {''.join(list(DTYPES))}")

#         assert offset >= 0, "Offset must be non-negative"

#         self.shape = shape    # shape of the data, as a tuple=

#         self.dtype = dtype    # type of the data that is stored
#         self.device = device
#         self.stride = stride  # stride: increment when looking at consecutive index
#         self.offset = offset  #

#     def __str__(self):
#         pass

#     # pointers & data management
#     def data_ptr(self):
#         pass

#     def copy_(self):
#         """Return a deep copy of the data"""
#         pass

#     def fill_(self):
#         pass

#     def tolist(self):
#         pass

#     # cast the tensor to datatype
#     def int(self):
#         """Casts this storage to int type"""
#         pass

#     def short(self):
#         """Casts this storage to short type"""
#         pass

#     def float(self):
#         """Casts this storage to float type"""
#         pass

#     def double(self):
#         """Casts this storage to double type"""
#         pass

#     def long(self):
#         """Casts this storage to long type"""
#         pass

#     def bool(self):
#         """Casts this storage to bool type"""
#         pass

#     # device management, done later
#     def cpu(self):
#         pass

#     def cuda(self):
#         pass

#     def to(self, device:str):
#         pass
