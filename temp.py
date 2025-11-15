import habitat_sim

# Simulator backend config
backend_cfg = habitat_sim.SimulatorConfiguration()
backend_cfg.scene_id = "NONE"  # no scene

# Agent config
agent_cfg = habitat_sim.AgentConfiguration()

# Minimal camera sensor
sensor_spec = habitat_sim.CameraSensorSpec()
sensor_spec.uuid = "color"
sensor_spec.sensor_type = habitat_sim.SensorType.COLOR
sensor_spec.resolution = [256, 256]
sensor_spec.position = [0, 1.0, 0]

agent_cfg.sensor_specifications = [sensor_spec]

# Full configuration
cfg = habitat_sim.Configuration(backend_cfg, [agent_cfg])

# Try to create simulator
sim = habitat_sim.Simulator(cfg)
print("Simulator initialized:", sim)
