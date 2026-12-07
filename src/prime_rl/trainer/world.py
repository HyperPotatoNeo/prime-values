import os
import time
from contextlib import contextmanager
from uuid import uuid4


class World:
    """This class stores topology information for distributed training and inference settings by parsing environment variables set by torchrun."""

    def __init__(self):
        self.rank = int(os.environ.get("RANK", "0"))
        self.world_size = int(os.environ.get("WORLD_SIZE", "1"))
        self.local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        self.local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
        self._check_world()
        self.num_nodes = self.world_size // self.local_world_size

    def _check_world(self):
        assert 0 <= self.local_rank < self.local_world_size
        assert 0 <= self.rank < self.world_size
        assert self.local_world_size <= self.world_size
        # TODO: This is only true if we have evenly distributed node groups, which is probably a fair assumption (maybe at some point we want to run uneven node groups for pipelined inference)
        assert self.world_size % self.local_world_size == 0

    @property
    def is_master(self):
        return self.rank == 0

    def __repr__(self):
        return f"World(world_size={self.world_size}, rank={self.rank}, local_rank={self.local_rank}, local_world_size={self.local_world_size}, num_nodes={self.num_nodes})"


# Singleton instance of World
_WORLD: World | None = None


def get_world() -> World:
    """Returns the World. If not initialized, it will initialize."""
    global _WORLD
    if _WORLD is None:
        _WORLD = World()
    return _WORLD


def reset_world():
    global _WORLD
    _WORLD = None


@contextmanager
def wait_for_rank_zero_io(name: str, *, enabled: bool, poll_interval: float = 1.0):
    """Let rank zero finish startup I/O before peers proceed, outside timed training collectives."""
    if not enabled:
        yield
        return
    import torch.distributed as dist

    master = dist.get_rank() == 0
    # Torchrun can reuse the store across restarts. A previous result must never release these peers.
    key = [f"{name}/{uuid4().hex}" if master else None]
    dist.broadcast_object_list(key, src=0)
    store = dist.distributed_c10d._get_default_store()
    if master:
        try:
            yield
        except Exception as error:
            store.set(key[0], f"{type(error).__name__}: {error}".encode())
            raise
        store.set(key[0], b"")
    else:
        while not store.check(key):
            time.sleep(poll_interval)
        if error := store.get(key[0]):
            raise RuntimeError(f"{name} failed on rank zero: {error.decode()}")
        yield
