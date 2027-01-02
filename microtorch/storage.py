# Implementation of the main storage mechanism. Reuse the ideas from
# https://docs.pytorch.org/docs/2.15/storage.html
# Doc for ctypes: https://docs.python.org/3/library/ctypes.html

import ctypes

from microtorch.utils.errors import MicrotorchError
from .utils.colors import Colors, color

from .kernels.cpu import fill


class Storage:
    def __init__(self, size, device="cpu") -> None:
        self.size = size
        if device != "cpu": # raise error so we dont have silent bugs for later
            raise MicrotorchError(f"We currently only support cpu for device, but you have {device}")
        self.device = device
        self.buffer = (ctypes.c_float * size)() # create array of size size. ctypes sets memory to 0 by default.

    def __str__(self) -> str:
        return color("Storage(", Colors.BLUE) + color(f"size={self.size}, ", Colors.BRIGHT_CYAN) + color(f"buffer=[{', '.join(map(str, self[:10]))}{', ...])' if self.size > 10 else '])'}", Colors.ORANGE)
    
    def __repr__(self) -> str: 
        # return f"Storage({self.size}, {self.device}" # simple repr for now, no need to see the memory access.
        return self.__str__()

    def __getitem__(self, key):
        # assert 0 <= key < self.size # wouldnt work for slices
        return self.buffer[key]
    
    def __setitem__(self, key, value): # buffer implementation of setitem deletes the object stored at old key.
        self.buffer[key] = value
    
    def __len__(self) -> int:
        return len(self.buffer)
    
    def fill_(self, value: float):
        """Set the value to all entries in the buffer"""
        fill(self, value)
        return self