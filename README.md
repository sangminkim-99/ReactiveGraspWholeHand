# Real-Time Force Regulation for Whole-Hand Dexterous Grasping

> **Disclaimer:** The README is AI-generated. Please submit an issue if you find any problem.

Official minimal MuJoCo simulation code for **[Real-Time Force Regulation for Whole-Hand Dexterous Grasping](https://sangminkim-99.github.io/reactive-grasp-whole-hand/)** ([arXiv:2609.30082](https://arxiv.org/abs/2609.30082)).

- **`whole_hand_force/`**: Standalone core algorithm — Warp GPU SDF-based whole-hand geometric contact estimation (`udf_contact.py`, `link_surface_sampler.py`) and real-time OSQP force allocation (`force_allocator.py`) with friction pyramids, torque limits, and the actuation-consistency constraint.
- **`sim/`**: Single-process 27-DoF MuJoCo arm-hand simulation (**Flexiv Rizon 4 + Robotis HX5-D20 5-finger hand**), grasp-pose-guided reactive controller (`reaching → pregrasp_to_grasp → closing_gripper → stable_grasp` with sphere-vs-SDF object avoidance & automatic regrasping), fallback top-down targeting (`palm_target.py`), and a joint-position baseline (`controller.py`).
- **`assets/`**: Robot URDF/MJCF meshes and 3 representative YCB objects (`ycb_006_mustard_bottle`, `ycb_005_tomato_soup_can`, `ycb_077_rubiks_cube`) with cached CoACD convex decompositions and precomputed Dexonomy `grasp_predictions/`.
- **`demos/` & `scripts/`**: One-command environment setup, interactive/headless MuJoCo demos with live 3D contact spheres and allocated force arrows, and an optional upstream [Dexonomy](https://github.com/JYChen18/Dexonomy) adapter + standalone Pinocchio/Warp pregrasp generator for custom objects.

## Quickstart

```bash
bash scripts/setup_env.sh
conda activate reactive_grasp_wh
bash scripts/run_demo.sh mustard reactive
```

## Demos

Run the 27-DoF arm-hand system (`reaching → pregrasp_to_grasp → closing_gripper → stable_grasp` with automatic regrasping on object loss):

```bash
# Interactive MuJoCo viewer with live 3D contact spheres & allocated force arrows
python demos/run_arm_hand_demo.py --object mustard --method reactive
python demos/run_arm_hand_demo.py --object soup_can --method reactive
python demos/run_arm_hand_demo.py --object rubiks_cube --method reactive
```

*(In the interactive viewer, hold `Ctrl` + right-drag on the object to apply manual disturbances and watch the contact forces reallocate in real time.)*

### Methods & Ablations

| Flag | Description |
|---|---|
| `--method reactive` | **Ours**: whole-hand geometric contact estimation (all 21 links) + real-time QP force allocation with actuation-consistency constraint |
| `--method fingertip` | **Fingertip-only ablation**: restricts contact estimation to the 5 distal fingertip links |
| `--method no_achievable` | **Actuation-consistency ablation**: disables the null-space realizability constraint `N^T f_act ≈ 0` |
| `--method baseline` | **Joint-position baseline**: identical arm approach with a fixed open-to-close joint-position PD ramp |
| `--no-grasp-poses` | Disables precomputed `grasp_predictions/` and falls back to online top-down palm targeting |

### Headless Execution & Video Recording

```bash
MUJOCO_GL=egl python demos/run_arm_hand_demo.py \
  --object soup_can --method reactive \
  --headless --record results/soup_can_reactive.mp4
```

## Custom Objects & Optional Dexonomy Integration

The 3 bundled YCB objects already include precomputed `grasp_predictions/` so you can run all demos out of the box.

For **new custom objects**, you have two options:

1. **Zero-setup fallback**: place a mesh (`.obj` or `.ply`) in a directory and run directly:
   ```bash
   python demos/run_arm_hand_demo.py --object /path/to/my_object --no-grasp-poses
   ```
2. **Synthesize grasp poses via upstream [Dexonomy](https://github.com/JYChen18/Dexonomy)** (optional):
   ```bash
   # Clones JYChen18/Dexonomy into third_party/dexonomy (not required for bundled demos)
   bash scripts/setup_dexonomy.sh

   # Export standalone HX5-D20 MuJoCo XML for Dexonomy
   python scripts/convert_dexonomy_grasps.py \
     --export-hand-xml third_party/dexonomy/assets/hand/hx5_d20/hx5_d20.xml

   # Convert Dexonomy .npy outputs into grasp_predictions/ and compute pregrasp offsets
   python scripts/convert_dexonomy_grasps.py \
     --input /path/to/dexonomy_outputs \
     --mesh /path/to/my_object/textured_mesh.obj \
     --output-dir /path/to/my_object/grasp_predictions

   # Run the reactive grasp demo with the generated grasps
   python demos/run_arm_hand_demo.py --object /path/to/my_object --method reactive
   ```
   You can also recompute collision-free pregrasp offsets for any `grasp_predictions/` folder standalone (using Pinocchio + Warp SDF, no PyTorch/GraspQP needed):
   ```bash
   python scripts/generate_pregrasp.py \
     --mesh assets/objects/ycb_005_tomato_soup_can/textured_mesh.obj \
     --grasp-dir assets/objects/ycb_005_tomato_soup_can/grasp_predictions
   ```

## Repository Structure

```text
ReactiveGraspWholeHand/
├── whole_hand_force/               # Core algorithm (robot/sim-agnostic)
│   ├── udf_contact.py              # Warp GPU 128³ SDF grid + whole-hand contact detection
│   ├── link_surface_sampler.py     # URDF collision-surface FPS point sampling
│   ├── force_allocator.py          # OSQP rank-6 lifted QP (friction, torque limits, actuation consistency)
│   └── kinematics.py               # Minimal Pinocchio FK, contact Jacobians, clamped velocity fields
├── sim/
│   ├── arm_hand_env.py             # Single-process MuJoCo env + live 3D force-arrow overlays
│   ├── grasp_data.py               # Grasp candidate loader, table-feasibility filter, fingertip targets
│   ├── sqp_path.py                 # 3D heuristic + batched OSQP SQP detour path planner
│   ├── palm_target.py              # Fallback online top-down palm target from object mesh
│   └── controller.py               # 27-DoF reactive force-regulation controller & joint-position baseline
├── configs/
│   └── arm_hand_default.yaml       # Tuned Flexiv Rizon 4 + Robotis HX5-D20 parameters
├── assets/
│   ├── robot/                      # Flexiv Rizon 4 + Robotis HX5-D20 URDF/MJCF, spheres, and meshes
│   └── objects/                    # 3 YCB objects with CoACD convexifications & grasp_predictions/
├── demos/
│   └── run_arm_hand_demo.py        # Interactive & headless demo runner
└── scripts/
    ├── setup_env.sh                # Minimal conda environment installer
    ├── run_demo.sh                 # Quickstart demo wrapper
    ├── setup_dexonomy.sh           # Optional third_party/dexonomy installer
    ├── convert_dexonomy_grasps.py  # Upstream Dexonomy -> grasp_predictions/ adapter & hand XML exporter
    └── generate_pregrasp.py        # Standalone Pinocchio + Warp SDF pregrasp offset generator
```

## Citation

```bibtex
@article{kim2026wholehand,
  title   = {Real-Time Force Regulation for Whole-Hand Dexterous Grasping},
  author  = {Kim, Sang Min and Alexiev, Alexander and Lin, Tzu-Yuan and Kim, Sangbae and Kim, Young Min and Lee, Yonghyeon},
  journal = {arXiv preprint arXiv:2609.30082},
  year    = {2026}
}
```
