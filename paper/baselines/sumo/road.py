"""The calls the station controllers make to a running SUMO (libsumo or TraCI)."""
from __future__ import annotations

SLOT_M = 5.0 + 2.5          # vehicle length plus minimum gap


class Road:
    """Vehicle removal and insertion, free space and teleport count."""

    def __init__(self, sim):
        self.sim = sim
        self._inserted = 0
        self._teleported = set()

    def arrived(self):
        return list(self.sim.simulation.getArrivedIDList())

    def running_count(self):
        return int(self.sim.vehicle.getIDCount())

    def remove(self, vid):
        self.sim.vehicle.remove(vid)

    def insert(self, vid, route, type_id):
        route_id = f"rt_{self._inserted}"
        self._inserted += 1
        self.sim.route.add(route_id, list(route))
        self.sim.vehicle.add(vid, route_id, typeID=type_id)

    def room(self, edge):
        """Vehicles that still fit on ``edge``."""
        lanes = int(self.sim.edge.getLaneNumber(edge))
        length = float(self.sim.lane.getLength(f"{edge}_0"))
        capacity = max(1.0, lanes * length / SLOT_M)
        return max(0.0, capacity - float(self.sim.edge.getLastStepVehicleNumber(edge)))

    def teleports(self):
        """Vehicles teleported so far."""
        self._teleported.update(self.sim.simulation.getStartingTeleportIDList())
        self._teleported.update(self.sim.simulation.getEndingTeleportIDList())
        return len(self._teleported)


class SubscribedRoad(Road):
    """Reads speed, route position and odometer of all vehicles in one call per step."""

    def __init__(self, sim):
        super().__init__(sim)
        tc = sim.constants
        self._vars = [tc.VAR_SPEED, tc.VAR_ROUTE_INDEX, tc.VAR_DISTANCE]
        self._subscribed = set()

    def poll(self):
        """``{vehicle: (speed m/s, route index, odometer m)}`` after the last step."""
        vehicle = self.sim.vehicle
        speed, index, distance = self._vars
        out = {vid: (float(d[speed]), int(d[index]), float(d[distance]))
               for vid, d in vehicle.getAllSubscriptionResults().items()}
        running = None
        for vid in self.sim.simulation.getDepartedIDList():
            if vid in out:
                continue
            if running is None:
                running = set(vehicle.getIDList())
            if vid not in running:
                continue                      # departed and arrived in one step
            out[vid] = (float(vehicle.getSpeed(vid)), int(vehicle.getRouteIndex(vid)),
                        float(vehicle.getDistance(vid)))
            vehicle.subscribe(vid, self._vars)
            self._subscribed.add(vid)
        return out

    def remove(self, vid):
        if vid in self._subscribed:           # a subscription would outlive the vehicle
            self.sim.vehicle.unsubscribe(vid)
            self._subscribed.discard(vid)
        super().remove(vid)
