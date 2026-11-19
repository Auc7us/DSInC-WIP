# DSInC

## Setup

From the repo root:
```
./setup_env_5090.sh          # creates conda env: hb
./setup_vlfm_server_env.sh   # creates conda env: cr_vlfm, downloads model weights
```

Data goes under `data/`:
```
data/
  scene_datasets/hm3d_v0.2/
  objectnav_hm3d_v2/val/
```

## Start the model servers

In a separate terminal:
```
cd third_party/vlfm
conda activate cr_vlfm
./scripts/launch_vlm_servers.sh
```

## Run

All runs are launched from the repo root with `./run_eval_headless.sh`.

### 2 agents, with communication
```
./run_eval_headless.sh \
  -d ./DSInC_EXP/<run_name> \
  --exp_name eval_s0 \
  --task_config tasks/multi_objectnav_hm3d_2agent.yaml \
  --seed 1 \
  --num_agents 2 \
  --comm_schedule fixed \
  --comm_fuse_window 8 \
  --comm_fusion_mode cosine \
  --comm_fusion_mu 0.8642911314964294 \
  --comm_fusion_beta 0.08554711937904358 \
  --comm_novelty_threshold 0.85 \
  --comm_novelty_beta 0.003 \
  --comm_redundancy_patience 5 \
  --comm_same_start_post_init_steps 15 \
  --comm_frontier_coordination on \
  --comm_frontier_conflict_radius 2.0 \
  --comm_frontier_cost_weight 0.1 \
  --comm_frontier_coverage_weight 0.5 \
  --comm_frontier_claim_ttl 5 \
  --comm_novelty_gate on \
  --comm_independence_progress_m 1.5 \
  --comm_independence_views 5 \
  --spawn_max_separation_m 2.0 \
  --comm_packet_drop_prob 0.0 \
  --goal_distance_axes xz
```

### 2 agents, no communication
Same command as above, with these flags added at the end:
```
  --no_comm \
  --comm_frontier_coordination off \
  --comm_novelty_gate off
```

### Optional flags
```
--comm_descriptor eigenplaces    # default: blip2
--comm_packet_drop_prob 0.33     # drop rate for comm packets
--comm_fusion_mode mean          # or: latest, cosine
```
With `--comm_descriptor eigenplaces`, also use:
```
--comm_fusion_mu 0.7314023971557617 \
--comm_fusion_beta 0.10041782259941101 \
--comm_novelty_threshold 0.66
```
and set `TORCH_HOME=<repo>/data/torch_hub` before launching.

## Shards

Split the episodes across N processes. Run one command per shard, each with its own `--exp_name`:
```
--num_shards 8 --shard_index 0 --exp_name eval_s0
--num_shards 8 --shard_index 1 --exp_name eval_s1
...
--num_shards 8 --shard_index 7 --exp_name eval_s7
```

## Resume

Rerun the same shard command with the next episode number (episodes already in that shard's `episode_metrics.csv` + 1):
```
--resume_episode_index <n>
```

## Results

```
python compute_sr_spl.py --logs-dir ./DSInC_EXP/<run_name>/logs
```

Per-episode results: `DSInC_EXP/<run_name>/logs/eval_s*/episode_metrics.csv`
