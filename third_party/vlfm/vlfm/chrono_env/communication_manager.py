import random


class FusedFeatureExchangeManager:
    def __init__(self, drop_probability: float = 0.0, seed: int = 0):
        if not 0.0 <= float(drop_probability) <= 1.0:
            raise ValueError("drop_probability must be in [0, 1]")
        self.buffers = {}
        self.drop_probability = float(drop_probability)
        self._rng = random.Random(int(seed))
        self.packets_attempted = 0
        self.packets_dropped = 0
        self.packet_deliveries = 0

    def register_agent(self, agent_id: int):
        if agent_id in self.buffers:
            raise ValueError(f"agent {agent_id} already registered")
        self.buffers[agent_id] = []

    def push(self, sender_id: int, feat):
        self.packets_attempted += 1
        if self.drop_probability > 0.0 and self._rng.random() < self.drop_probability:
            self.packets_dropped += 1
            return False
        for aid, buf in self.buffers.items():
            if aid != sender_id:
                buf.append(feat)
                self.packet_deliveries += 1
        return True

    def retrieve(self, receiver_id: int):
        feats = list(self.buffers.get(receiver_id, []))
        self.buffers[receiver_id] = []
        return feats

    def reset(self, seed=None):
        for agent_id in self.buffers:
            self.buffers[agent_id] = []
        if seed is not None:
            self._rng.seed(int(seed))
        self.packets_attempted = 0
        self.packets_dropped = 0
        self.packet_deliveries = 0

    def stats(self):
        return {
            "attempted": self.packets_attempted,
            "dropped": self.packets_dropped,
            "deliveries": self.packet_deliveries,
        }
