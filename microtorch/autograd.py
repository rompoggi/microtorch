# df/dz = df/ds * ds/dz, so when we compute grad with respect to input, we must pass df/ds to compute df/dz, while ds/dz is computed locally.

from contextlib import contextmanager

recording = True


class Node:
    """One node in the computational tree, with its source and grad"""
    def __init__(self, inputs, backward_fn):
        self.inputs = inputs
        self.backward_fn = backward_fn

# Forward
def record(out, inputs, backward_fn):
    """Attach a Node to out if an input needs a gradient. Returns out."""
    if recording and any(t.requires_grad for t in inputs):
        out.requires_grad = True
        out.grad_fn = Node(inputs, backward_fn)
    return out

@contextmanager
def no_grad(): # with microtorch.no_grad() to ensure we don't record grads
    global recording
    before = recording # keep track of state before no grad
    recording = False
    try:
        yield
    finally:
        recording = before

# Backward
def topological_order(root):
    """All tensors behind root that need a gradient, inputs before outputs."""
    topo = []
    visited = set()
    def aux(v):
        if v not in visited and v.requires_grad:
            visited.add(v)
            if v.grad_fn:
                for child in v.grad_fn.inputs:
                    aux(child)
            topo.append(v)
    aux(root)
    return topo

def backward(root, grad):
    """Walk that list in reverse and fill .grad on the leaves."""
    order = reversed(topological_order(root))
    
    grads = {root: grad}
    
    with no_grad():
        for v in order:
            g = grads[v]
            if v.grad_fn is None: # v is a leaf
                v.grad = g if v.grad is None else v.grad + g
            else: # non leaf
                xs = v.grad_fn.inputs
                gradxs = v.grad_fn.backward_fn(g, *xs)
                assert isinstance(gradxs, tuple), "backward_fn must return a tuple."
                for x, gradx in zip(xs, gradxs):
                    if x.requires_grad:
                        grads[x] = gradx if x not in grads else grads[x] + gradx