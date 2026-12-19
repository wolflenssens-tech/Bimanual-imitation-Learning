# 8. RLT (experimental)

RLT (RL Token) improves a SmolVLA model that you already trained. SmolVLA itself stays frozen. A small network, the RL head, changes its joint targets by at most 5 degrees. After every run you press success or fail and the head learns from it while you reset the blocks.

<img src="images/rlt-loop.svg" alt="SmolVLA plans a move, a small RL head adjusts it by at most 5 degrees, the robot runs it, you press success or fail, and the head learns" width="100%">

RLT runs on the robot. Its success rate has not been compared with plain SmolVLA yet.

## RLT or HIL-SERL

| | [HIL-SERL](07-hil-serl.md) | RLT |
|---|---|---|
| Starts from | A policy that knows nothing | A trained SmolVLA |
| Reward | A classifier looks at the cameras | You press success or fail |
| Learns | While the robot runs | After each run |

## Try it

You need the same arms, cameras and server as in the basics, plus a SmolVLA model trained on your task. The code, the guide and the full explanation are in [smolvla-RL](https://github.com/wolflenssens-tech/smolvla-RL).
