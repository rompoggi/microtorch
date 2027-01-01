# File for custom errors, useful later.

from .colors import color, Colors

class MicrotorchError(Exception):
    def __init__(self, message, errors=None):
        super().__init__(message)
        self.message = message
        
        self.errors = errors
        
    def __str__(self):
        return color(self.message, Colors.RED)

# Possible errors:
#   ShapeError
#   KernelError
#   MemoryError
