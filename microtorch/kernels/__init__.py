from . import cpu

BACKENDS = {"cpu": cpu} # for later, so that we can call BACKEND[device].add(*args) for general functions.
