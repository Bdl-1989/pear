# Fast-RUA and PEAR on one LIBERO task

Both systems ran LIBERO Spatial task 0 from initial state 0. The goal was to put the black bowl on the plate.
Each run had a limit of 220 simulator steps.

| Metric | Fast-RUA | PEAR with thinking on (`xhigh`) | PEAR with thinking off |
|---|---:|---:|---:|
| Task result | Success | Success | Failure |
| Model turns | 6 | 10 | 28 |
| Simulator steps | 134 | 118 | 220 |
| Median time per model request | 4.86 s | 18.29 s | 4.74 s |
| Total time spent on model requests | 30.37 s | 517.51 s | 128.95 s |

Fast-RUA finished the full run in **44.8 seconds**. It used SAM3 to find the bowl. It used depth data to measure where
the bowl and plate were. In one model turn, it lowered the arm, closed the gripper, checked whether it held the bowl,
and lifted it.

PEAR estimated how to move from two camera images and the gripper pose. With `xhigh`, it lined up with the bowl,
picked it up, and lowered it onto the plate. Finding the bowl and finding the plate took about 70% of its model time.
With thinking off, it lowered the arm too early and never closed the gripper.

A Fast-RUA turn can run several tool calls. A PEAR turn issues one robot action. The request times in the table
measure time spent waiting for the model. Fast-RUA's full run time also includes setup and tool execution.

This was one run per setup. The systems use different models, tools, and motion controllers. More runs would be
needed to compare their overall success rates.

## Local records

- Fast-RUA results and request timings are in `result.json` and `events.jsonl` under
  `/home/teleop-rw8/Projects/Fast-RUA/runs/eval_libero/libero_spatial_t0_s0-20261211T202220/`.
- The PEAR traces and side-by-side camera images are in `/tmp/pear-reasoning-comparison/`.
