# Vehicle Inspection & Testing Simulation

A simulated inspection cell in which a single 6-axis industrial robot examines
a vehicle with a wrist-mounted virtual RGB-D camera. The whole process is
started with one button and ends with a written report.

The robot is an ABB IRB 2600-12/1.65. It travels on a linear rail beside a
vehicle raised on a lift. The project is written in Python and visualised in
Swift.

## Inspection process

| Stage | What happens |
|---|---|
| Calibration | Zhang's method (intrinsics) and hand-eye calibration (camera to flange) |
| 1. Exterior | Side scan for scratches, dents, cracks and rust |
| 2. Undercarriage | Views beneath the vehicle (see Known limitations) |
| 3. Component | Presence check of the two near-side wheels |
| 4. Defect detection | Each candidate is re-examined using an EKF, PBVS and PID |
| 5. Final quality | Verdict and report |

The verdict is `FAIL` if a defect is confirmed or a wheel is missing,
`INCOMPLETE` if nothing is found but a viewpoint was skipped, and `PASS`
otherwise.

## Architecture

| Module | Responsibility |
|---|---|
| `config.py` | Robot, camera, control and vision parameters |
| `fk.py`, `ik.py` | Forward and inverse kinematics |
| `traj.py` | Joint-space and Cartesian trajectories |
| `collision.py` | Capsule-to-triangle intersection tests (no AABB) |
| `velocity.py` | Resolved Motion Rate Control |
| `singularity.py` | Manipulability assessment and damped least squares |
| `controller.py` | Cartesian PID controller |
| `visual_servoing.py` | Position-based visual servoing |
| `estimator.py` | EKF for target position, surface normal and viewpoint |
| `calibration.py` | RGB-D camera calibration routines |
| `camera.py` | Software-rendered virtual RGB-D camera |
| `preprocessing.py` | Depth cleaning, background removal, pixel classes |
| `recognition.py` | Wheel and defect recognition with classical vision |
| `postprocessing.py` | Confidence filtering, NMS and image selection |
| `simulation.py` | Swift scene (visuals only) |
| `get_stl.py` | STL generation for the scene |
| `gui.py` | Operator interface (PySide6) |
| `main.py` | Orchestrates the complete inspection |

Data flow during inspection:

```text
camera -> preprocessing -> recognition -> postprocessing
                                              |
                                              v
report <- visual servoing / PID <- estimator (EKF)
              |
              v
   velocity (RMRC) + singularity (DLS) + collision check
```

## Conventions

- Units are metres, radians and seconds.
- World frame: z up, vehicle centred at x = 0, y = 0. The robot works on the
  negative y side.
- Poses are 4x4 homogeneous transforms.
- Values marked `ASSUMED` in the code are design choices, not datasheet data.

## Installation

Python 3.12 is required.

```bash
python3.12 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Some dependencies may need a C++ compiler to build.

## Usage

```bash
python get_stl.py               # generate the scene meshes
python main.py                  # GUI and Swift, then press Start
python main.py --no-swift       # GUI only
python main.py --recalibrate    # ignore the saved calibration
pytest -v                       # run the tests
```

## Operator interface

- **Start** runs the full inspection.
- **Pause / Resume** holds and continues the process.
- **E-STOP** (or `Esc`) aborts it. **Reset** returns to the initial state.
- Joint and velocity sliders allow manual motion while idle or paused.

The E-STOP is a software function of a simulation. It is not a safety device.

## Output

Results are written to `results/`:

- `report.json`: verdict, defects (type, position, length, score), wheel
  checks, skipped viewpoints and calibration error
- `calibration.json`: camera matrix, distortion and camera-to-flange transform
- `defect_<n>_<type>.png`: annotated image of each confirmed defect

## Example run

One run with the four sample defects produced:

- verdict `FAIL`, with scratch, dent, crack and rust confirmed
- both near-side wheels detected
- calibration reprojection error of about 0.24 px
- all three undercarriage viewpoints skipped

## Known limitations

- The undercarriage viewpoints are not reached with the current layout, and no
  automatic underbody defect detection exists.
- Only the near side of the vehicle is inspected.
- Images have no glare, dirt or realistic sensor noise.
- Defect recognition assumes a saturated, known paint colour. It can produce
  false positives.
- The virtual colour and depth images are perfectly aligned.
- The robot model and results are not validated on real hardware.

## References

- ABB, *Product specification IRB 2600*, 3HAC035959-001
- Z. Zhang, "A flexible new technique for camera calibration", IEEE TPAMI, 2000
- P. Corke, Robotics Toolbox for Python
- `ir-support` packages (robot model)

## License

MIT for the code in this repository. See [LICENSE.md](LICENSE.md).
Third-party packages, models and documents keep their own licenses.