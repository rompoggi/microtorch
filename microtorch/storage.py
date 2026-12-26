# Implementation of the main storage mechanism. Reuse the ideas from
# https://docs.pytorch.org/docs/2.15/storage.html
# Doc for ctypes: https://docs.python.org/3/library/ctypes.html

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
