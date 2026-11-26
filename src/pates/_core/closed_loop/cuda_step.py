"""Small fixed-buffer adapter for replaying a captured station operation."""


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
