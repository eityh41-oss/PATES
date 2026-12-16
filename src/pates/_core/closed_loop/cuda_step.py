"""CUDA graph capture helper and a fixed-buffer adapter for station replays."""

import contextlib
import inspect
import threading

# One graph capture at a time per process: entering ``torch.cuda.graph`` empties
# the caching allocator of every device, which PyTorch refuses while another
# thread is capturing.
_CAPTURE_LOCK = threading.Lock()


@contextlib.contextmanager
def graph_capture(torch, graph, device):
    """Record ``graph`` on ``device`` inside the ``with`` block.

    Each capture gets its own side stream on ``device``. ``torch.cuda.graph``
    would otherwise reuse one process-wide capture stream, created on whichever
    device captured first, so a later capture on another device would record an
    empty graph. Captures from several threads (one per device, as in a
    scenario campaign) are serialised, and where PyTorch supports it capture
    errors are checked per thread, so the other threads keep running their
    work while one of them captures.
    """
    kwargs = {"stream": torch.cuda.Stream(device=device)}
    if "capture_error_mode" in inspect.signature(torch.cuda.graph.__init__).parameters:
        kwargs["capture_error_mode"] = "thread_local"
    with _CAPTURE_LOCK, torch.cuda.graph(graph, **kwargs):
        yield


class CapturedStep:
    def __init__(self, engine, graph, static_in, static_room, passed, entered,
                 ticks=True):
        self.engine = engine
        self.graph = graph
        self.static_in = static_in
        self.static_room = static_room
        self.passed = passed
        self.entered = entered
        self.ticks = ticks

    def replay(self, arrivals=None, room=None):
        torch = self.engine.torch
        if self.static_in is None:
            if arrivals is not None:
                raise ValueError("this graph was captured without an admission")
        else:
            if arrivals is None:
                raise ValueError("this graph admits, so it needs arrivals")
            self.static_in.copy_(
                arrivals if torch.is_tensor(arrivals) else self.engine._f(arrivals)
            )
        if self.static_room is None:
            if room is not None:
                raise ValueError(
                    "this graph was captured with room=None; room would be ignored"
                )
        else:
            if room is None:
                raise ValueError("this graph was captured with a room argument")
            self.static_room.copy_(
                room if torch.is_tensor(room) else self.engine._f(room)
            )
        self.graph.replay()
        if self.ticks:
            self.engine._tick_host_clock()
        return self.passed, self.entered
