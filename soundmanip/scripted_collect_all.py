"""Scripted expert that puts all four cubes in the green box, recorded as a LeRobot dataset.

    MUJOCO_GL=egl python soundmanip/scripted_collect_all.py --num-episodes 50

Only episodes that end with every cube in the box are saved. With --recovery, each episode instead
starts with the arm off to one side of a cube and shows the correction, grasp and placement of that cube.
"""

import argparse
import importlib.util
import json
import logging
import math
import signal
from pathlib import Path

import mujoco
import numpy as np

from lerobot.datasets import LeRobotDataset, VideoEncodingManager
from lerobot.utils.utils import init_logging
from lerobot.utils.visualization_utils import (
    init_visualization,
    log_visualization_data,
    shutdown_visualization,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASETS_DIR = REPO_ROOT.parents[1] / "data" / "datasets"
DATASET_NAME = "so101-tabletop-all"
FPS = 30
ARM = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
JOINT_NAMES = [f"{joint}.pos" for joint in (*ARM, "gripper")]
CAMERAS = ("front", "wrist")

# Center of a held cube in the `gripper` body frame, where the jaws point along -z and close along x.
GRASP_POINT = np.array([0.010, 0.0, -0.088])
GRIPPER_OPEN = 45.0
GRIPPER_NARROW = 33.0  # For cubes with a close neighbor.
GRIPPER_CLOSED = 0.0
GRASP_ABOVE_CENTER = 0.005
CARRY_Z = 0.12
RELEASE_Z = 0.075
HELD_RADIUS = 0.03
BOX_SLOT = 0.022  # Offset of the four slots from the box center.
MIN_BODY_Z = 0.02

MISSED_FRACTION = 0.3  # Recovery episodes that start low beside the cube, as after a missed grasp.

CANONICAL_TASK = "Put all the cubes in the green box."
CANONICAL_EVERY = 5
# Must not name a picking order (the expert's is random) or exceed SmolVLA's 48 tokens.
PARAPHRASES = (
    "Place all the cubes in the green box.",
    "Put every cube into the green box.",
    "Move all four cubes into the green box.",
    "Drop all of the cubes into the green box.",
    "Load the cubes into the green box.",
    "Transfer every cube to the green box.",
    "Pack all the cubes into the green box.",
    "Collect all the cubes in the green box.",
    "Gather the four cubes and put them in the green box.",
    "Fill the green box with all the cubes.",
    "Pick up all the cubes and place them in the green box.",
    "Pick up each cube and put it in the green box.",
    "Grab every cube and drop it into the green box.",
    "Pick up the cubes one by one and place them in the green box.",
    "Take each cube from the table and set it inside the green box.",
    "Lift the cubes off the table and put them all in the box.",
    "One at a time, move the cubes into the green box.",
    "Grasp each of the four cubes and release it in the green box.",
    "Put all the blocks in the green box.",
    "Place the wooden blocks into the green container.",
    "Move every block into the green bin.",
    "Put the four colored cubes in the green container.",
    "Pick up all the blocks and drop them in the bin.",
    "Put all the small wooden cubes in the open box.",
    "Put the red, green, blue and yellow cubes in the green box.",
    "Place the yellow, blue, green and red cubes into the box.",
    "Pick up the blue, red, yellow and green blocks and put them in the green box.",
    "Move the cubes of every color into the green box.",
    "Clear the table by putting all the cubes in the green box.",
    "Tidy up the cubes into the green box.",
    "Clean up the table: every cube goes in the green box.",
    "Make sure all four cubes end up inside the green box.",
    "All the cubes should be in the green box.",
    "Leave no cubes on the table; put them all in the green box.",
    "Store all the cubes in the green box.",
    "Can you put all the cubes in the green box?",
    "Please place every cube in the green box.",
    "Could you clear the cubes off the table and into the green box?",
    "put all cubes in the box",
    "all blocks into the green box",
)


def episode_task(episode_index: int, seed: int = 0) -> str:
    """Canonical task every fifth episode, otherwise paraphrases in shuffled order without early repeats."""
    if episode_index % CANONICAL_EVERY == 0:
        return CANONICAL_TASK
    paraphrase = episode_index - episode_index // CANONICAL_EVERY - 1
    cycle, position = divmod(paraphrase, len(PARAPHRASES))
    return PARAPHRASES[np.random.default_rng([seed, cycle]).permutation(len(PARAPHRASES))[position]]


class EpisodeOver(Exception):
    pass


class PlanningFailed(Exception):
    pass


def load_env_module(path: Path):
    spec = importlib.util.spec_from_file_location("so101_tabletop_env", path / "env.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def smoothstep(t: float) -> float:
    return t * t * (3 - 2 * t)


def dls(jac: np.ndarray, damping: float) -> np.ndarray:
    """Damped least-squares pseudo-inverse."""
    return jac.T @ np.linalg.inv(jac @ jac.T + damping**2 * np.eye(jac.shape[0]))


class Expert:
    def __init__(self, env, envmod, obs: dict, rng: np.random.Generator, on_step, max_attempts: int):
        self.env, self.envmod, self.obs, self.rng, self.on_step = env, envmod, obs, rng, on_step
        self.max_attempts = max_attempts
        self.m, self.d = env._world.model, env._world.data
        self.scratch = mujoco.MjData(self.m)
        self.qadr = np.array([self.m.joint(j).qposadr[0] for j in ARM])
        self.dofadr = np.array([self.m.joint(j).dofadr[0] for j in ARM])
        self.qrange = np.array([self.m.joint(j).range for j in ARM])
        self.gripper_body = self.m.body("gripper").id
        self.gripper_qadr = self.m.joint("gripper").qposadr[0]
        self.gripper_range = self.m.joint("gripper").range
        self.link_bodies = [self.m.body(n).id for n in ("upper_arm", "lower_arm", "wrist", "gripper")]
        self.cubes = {name: self.m.body(name).id for name in envmod.CUBE_BODIES}
        self.box = self.m.body(envmod.BOX_BODY).id
        self.is_arm = self.m.body_rootid == self.m.body_rootid[self.gripper_body]
        speed = rng.uniform(0.8, 1.2)
        self.joint_speed = np.deg2rad(50.0) * speed
        self.linear_speed = 0.10 * speed
        self.cmd_q = self.d.qpos[self.qadr].copy()
        self.cmd_gripper = float(obs["agent_pos"][5])
        self.steps = 0
        self.recording = True
        self.success = False
        self.seeds = [
            np.deg2rad([pan, lift, 40.0, 60.0, 0.0]) for pan in (-60, -30, 0, 30, 60) for lift in (-20, 20)
        ]

    def _send(self) -> None:
        action = np.append(np.rad2deg(self.cmd_q), self.cmd_gripper).astype(np.float32)
        if self.recording:
            self.on_step(self.obs, action)
            self.steps += 1
        self.obs, _, _, truncated, info = self.env.step(action)
        # Don't stop on success: the env reports it while the last cube is still in the gripper.
        self.success = bool(info["is_success"])
        if truncated:
            raise EpisodeOver

    def hold(self, steps: int) -> None:
        for _ in range(steps):
            self._send()

    def settle(self, tolerance_deg: float = 2.0, max_steps: int = 15) -> None:
        for _ in range(max_steps):
            if np.max(np.abs(self.d.qpos[self.qadr] - self.cmd_q)) < np.deg2rad(tolerance_deg):
                return
            self._send()

    def _fk(self, q: np.ndarray, gripper: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Grasp point and gripper rotation at `q`, computed on the scratch state."""
        s = self.scratch
        s.qpos[:] = self.d.qpos
        s.qpos[self.qadr] = q
        if gripper is not None:
            low, high = self.gripper_range
            s.qpos[self.gripper_qadr] = low + gripper / 100 * (high - low)
        mujoco.mj_kinematics(self.m, s)
        mujoco.mj_comPos(self.m, s)
        rot = s.xmat[self.gripper_body].reshape(3, 3)
        return s.xpos[self.gripper_body] + rot @ GRASP_POINT, rot

    @staticmethod
    def _orientation_error(rot: np.ndarray, yaw: float | None) -> np.ndarray:
        """Rotation that points the jaws down and, if given, aligns their closing axis with `yaw`."""
        error = np.cross(-rot[:, 2], [0.0, 0.0, -1.0])
        if yaw is not None:
            jaw = rot[:, 0]
            diff = (yaw - math.atan2(jaw[1], jaw[0]) + math.pi) % (2 * math.pi) - math.pi
            error = error + np.array([0.0, 0.0, diff])
        return error

    def ik(self, target: np.ndarray, yaw: float | None, seed: np.ndarray, iters: int = 100):
        """Reach `target` with the grasp point; point the jaws down as far as the arm's reach allows."""
        q = seed.copy()
        jacp, jacr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        for _ in range(iters):
            point, rot = self._fk(q)
            pos_error = target - point
            ori_error = self._orientation_error(rot, yaw)
            if np.linalg.norm(pos_error) < 1e-3 and np.linalg.norm(ori_error) < 0.02:
                break
            mujoco.mj_jac(self.m, self.scratch, jacp, jacr, point, self.gripper_body)
            jp, jr = jacp[:, self.dofadr], jacr[:, self.dofadr]
            # Freeze joints pushed against a limit and re-solve with the others.
            free = np.ones(len(ARM), dtype=bool)
            for _ in ARM:
                jpf, jrf = jp * free, jr * free
                # Orientation is solved in the position task's null space.
                jp_pinv = dls(jpf, 1e-2)
                dq = jp_pinv @ pos_error
                null = np.diag(free.astype(float)) - jp_pinv @ jpf
                dq += null @ dls(jrf @ null, 5e-2) @ (ori_error - jrf @ dq)
                blocked = free & (((q <= self.qrange[:, 0]) & (dq < 0)) | ((q >= self.qrange[:, 1]) & (dq > 0)))
                if not blocked.any():
                    break
                free &= ~blocked
            q = np.clip(q + np.clip(dq, -0.2, 0.2), self.qrange[:, 0], self.qrange[:, 1])
        point, rot = self._fk(q)
        clear = all(self.scratch.xpos[b][2] > MIN_BODY_Z for b in self.link_bodies)
        return q, np.linalg.norm(target - point), np.linalg.norm(self._orientation_error(rot, yaw)), clear

    def solve(self, target: np.ndarray, yaw: float | None) -> np.ndarray:
        best = None
        for seed in (self.cmd_q, *self.seeds):
            q, pos_error, ori_error, clear = self.ik(target, yaw, seed)
            if pos_error > 4e-3 or not clear:
                continue
            cost = ori_error + 0.05 * np.abs(q - self.cmd_q).sum()
            if best is None or cost < best[0]:
                best = (cost, q)
        if best is None:
            raise PlanningFailed(f"no IK solution for {np.round(target, 3).tolist()}")
        return best[1]

    def move_joints(self, goal: np.ndarray, gripper: float | None = None) -> None:
        q0, g0 = self.cmd_q.copy(), self.cmd_gripper
        g1 = g0 if gripper is None else gripper
        arm_steps = math.ceil(np.max(np.abs(goal - q0)) / self.joint_speed * FPS)
        gripper_steps = math.ceil(abs(g1 - g0) / 120 * FPS)  # 120 %/s
        steps = max(1, arm_steps, gripper_steps)
        for i in range(1, steps + 1):
            s = smoothstep(i / steps)
            self.cmd_q = q0 + s * (goal - q0)
            self.cmd_gripper = g0 + s * (g1 - g0)
            self._send()
        self.settle()

    def move_linear(self, goal: np.ndarray, yaw: float | None) -> None:
        start, _ = self._fk(self.cmd_q)
        steps = max(1, math.ceil(np.linalg.norm(goal - start) / self.linear_speed * FPS))
        for i in range(1, steps + 1):
            target = start + smoothstep(i / steps) * (goal - start)
            q, pos_error, _, clear = self.ik(target, yaw, self.cmd_q, iters=40)
            if pos_error < 1e-2 and clear:
                self.cmd_q = q
            self._send()
        self.settle()

    def set_gripper(self, value: float, steps: int) -> None:
        g0 = self.cmd_gripper
        for i in range(1, steps + 1):
            self.cmd_gripper = g0 + (value - g0) * i / steps
            self._send()

    def in_box(self, name: str) -> bool:
        rot = self.d.xmat[self.box].reshape(3, 3)
        local = (self.d.xpos[self.cubes[name]] - self.d.xpos[self.box]) @ rot
        return bool(np.all(np.abs(local[:2]) < self.envmod.BOX_INNER_HALF) and local[2] < self.envmod.IN_BOX_MAX_HEIGHT)

    def free_slot(self) -> np.ndarray:
        """The box slot farthest from the cubes already in it."""
        rot = self.d.xmat[self.box].reshape(3, 3)
        signs = ((1, 1), (1, -1), (-1, 1), (-1, -1))
        slots = [self.d.xpos[self.box][:2] + rot[:2, :2] @ (BOX_SLOT * np.array(sign)) for sign in signs]
        placed = [self.d.xpos[b][:2] for name, b in self.cubes.items() if self.in_box(name)]
        if not placed:
            return slots[self.rng.integers(len(slots))]
        return max(slots, key=lambda xy: min(np.linalg.norm(xy - p) for p in placed))

    def hover(self, xy: np.ndarray) -> np.ndarray:
        """Joints for the highest reachable point above `xy`, from `CARRY_Z` down to `RELEASE_Z`."""
        z = CARRY_Z
        while True:
            try:
                return self.solve(np.array([xy[0], xy[1], z]), None)
            except PlanningFailed:
                z -= 0.02
                if z < RELEASE_Z:
                    raise

    def collides(self, q: np.ndarray, gripper: float, target_cube: str | None) -> bool:
        """Whether the arm would touch the table, the box or a cube other than `target_cube`."""
        s = self.scratch
        self._fk(q, gripper)
        mujoco.mj_collision(self.m, s)
        for contact in s.contact[: s.ncon]:
            bodies = self.m.geom_bodyid[[contact.geom1, contact.geom2]]
            arm = self.is_arm[bodies]
            if arm[0] != arm[1] and bodies[~arm][0] != self.cubes.get(target_cube):
                if self.m.body_weldid[bodies[arm][0]] != 0:  # The base stands on the table.
                    return True
        return False

    def plan_grasp(self, cube: str) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Return the cheapest (joints above the cube, grasp point, jaw yaw, gripper opening)."""
        body = self.cubes[cube]
        rot = self.d.xmat[body].reshape(3, 3)
        cube_yaw = math.atan2(rot[1, 0], rot[0, 0])
        position = self.d.xpos[body].copy()
        grasp = position + np.array([0.0, 0.0, GRASP_ABOVE_CENTER])
        best = None
        for quarter in range(4):
            yaw = cube_yaw + quarter * math.pi / 2
            try:
                q = self.solve(grasp, yaw)
            except PlanningFailed:
                continue
            _, rot = self._fk(q)
            error = np.linalg.norm(self._orientation_error(rot, yaw))
            column = [q]
            for z in np.arange(grasp[2] + 0.01, CARRY_Z + 1e-9, 0.01):
                q, pos_error, _, clear = self.ik(np.array([*grasp[:2], z]), yaw, column[-1])
                if pos_error > 4e-3 or not clear:
                    break
                column.append(q)
            shortfall = CARRY_Z - (grasp[2] + 0.01 * (len(column) - 1))
            for opening in (GRIPPER_OPEN, GRIPPER_NARROW):
                hits = sum(self.collides(q, opening, cube) for q in column)
                cost = (
                    2.0 * hits
                    + 20.0 * shortfall
                    + 2.0 * error
                    + 0.05 * np.abs(column[-1] - self.cmd_q).sum()
                    + (0.2 if opening == GRIPPER_NARROW else 0.0)
                )
                if best is None or cost < best[0]:
                    best = (cost, column[-1], grasp, yaw, opening)
        if best is None:
            raise PlanningFailed(f"no grasp for {cube} at {np.round(position, 3).tolist()}")
        return best[1:]

    def holding(self, cube: str) -> bool:
        point, _ = self._fk(self.d.qpos[self.qadr])
        return bool(np.linalg.norm(self.d.xpos[self.cubes[cube]] - point) < HELD_RADIUS)

    def pick_and_place(self, cube: str) -> bool:
        above_q, grasp, yaw, opening = self.plan_grasp(cube)
        above, _ = self._fk(above_q)
        self.move_joints(above_q, gripper=opening)
        return self.grasp_and_place(cube, grasp, above, yaw)

    def grasp_and_place(self, cube: str, grasp: np.ndarray, above: np.ndarray, yaw: float) -> bool:
        self.move_linear(grasp, yaw)
        self.set_gripper(GRIPPER_CLOSED, 12)
        self.hold(8)
        self.move_linear(above, yaw)
        if not self.holding(cube):
            logging.info("  %s slipped out of the gripper", cube)
            return False
        slot = self.free_slot()
        over_box = self.hover(slot)
        point, _ = self._fk(over_box)
        self.move_joints(over_box)
        self.move_linear(np.array([slot[0], slot[1], min(RELEASE_Z, point[2])]), None)
        self.set_gripper(GRIPPER_OPEN, 10)
        self.hold(10)
        self.move_linear(np.array([slot[0], slot[1], CARRY_Z]), None)
        return self.in_box(cube)

    def run(self) -> None:
        unreachable: set[str] = set()
        for _ in range(self.max_attempts):
            remaining = [c for c in self.cubes if not self.in_box(c) and c not in unreachable]
            if not remaining:
                break
            cube = remaining[self.rng.integers(len(remaining))]
            try:
                placed = self.pick_and_place(cube)
            except PlanningFailed as e:
                logging.info("  skipping %s: %s", cube, e)
                unreachable.add(cube)
                continue
            logging.info("  %s %s", cube, "placed" if placed else "missed")
        self.hold(15)  # Lets the last cube settle.

    def fill_box(self, names) -> None:
        """Put cubes straight into the box, without the arm."""
        for name in names:
            slot = self.free_slot()
            joint = self.m.body_jntadr[self.cubes[name]]
            qadr, dofadr = self.m.jnt_qposadr[joint], self.m.jnt_dofadr[joint]
            self.d.qpos[qadr : qadr + 3] = [slot[0], slot[1], self.d.xpos[self.box][2] + 0.03]
            self.d.qpos[qadr + 3 : qadr + 7] = self.d.xquat[self.box]
            self.d.qvel[dofadr : dofadr + 6] = 0.0
            mujoco.mj_forward(self.m, self.d)
        self.hold(15)

    def off_course_start(self, grasp: np.ndarray, yaw: float, above_q: np.ndarray, opening: float, missed: bool):
        """Sample (joints, grasp point, jaw yaw) beside the cube, with a collision-free way there and back."""
        for _ in range(50):
            angle = self.rng.uniform(-math.pi, math.pi)
            radius = self.rng.uniform(0.025 if missed else 0.010, 0.040)
            offset = radius * np.array([math.cos(angle), math.sin(angle), 0.0])
            start_yaw = yaw + self.rng.uniform(-0.3, 0.3)
            if missed:
                start = grasp + offset
                top = self._fk(above_q)[0] + offset
                path, gripper = np.linspace(top, start, 8), GRIPPER_CLOSED
            else:
                over_cube = np.array([grasp[0], grasp[1], self.rng.uniform(0.05, CARRY_Z)])
                start = over_cube + offset
                path, gripper = np.linspace(over_cube, start, 8), opening
            q = above_q
            joints = []
            for point in path:
                q, pos_error, _, clear = self.ik(point, start_yaw, q)
                if pos_error > 4e-3 or not clear or self.collides(q, gripper, None):
                    break
                joints.append(q)
            else:
                return joints[0] if missed else joints[-1], start, start_yaw
        raise PlanningFailed("no off-course start")

    def run_recovery(self) -> None:
        """Record one cube's pick and place from an off-course start; getting there is not recorded."""
        self.recording = False
        names = self.rng.permutation(list(self.cubes))
        self.fill_box(names[: self.rng.integers(len(names))])
        cube = str(names[-1])
        placed = False
        try:
            above_q, grasp, yaw, opening = self.plan_grasp(cube)
            above, _ = self._fk(above_q)
            missed = self.rng.random() < MISSED_FRACTION
            q, start, start_yaw = self.off_course_start(grasp, yaw, above_q, opening, missed)
            before = self.d.xpos[list(self.cubes.values())].copy()
            self.move_joints(q, gripper=GRIPPER_CLOSED if missed else opening)
            if missed:
                self.move_linear(start, start_yaw)
            self.hold(5)
            if np.abs(self.d.xpos[list(self.cubes.values())] - before).max() > 2e-3:
                raise PlanningFailed("the arm moved a cube on its way to the start")
            self.recording = True
            if missed:
                self.move_linear(np.array([start[0], start[1], above[2]]), start_yaw)
                self.move_joints(above_q, gripper=opening)
            else:
                self.move_joints(self.ik(np.array([grasp[0], grasp[1], start[2]]), yaw, q)[0])
            placed = self.grasp_and_place(cube, grasp, above, yaw)
        except PlanningFailed as e:
            logging.info("  skipping %s: %s", cube, e)
        self.success = placed
        logging.info("  %s %s", cube, "placed" if placed else "missed")


def dataset_features(height: int, width: int) -> dict:
    vector = {"dtype": "float32", "shape": (len(JOINT_NAMES),), "names": JOINT_NAMES}
    image = {"dtype": "video", "shape": (height, width, 3), "names": ["height", "width", "channels"]}
    return {
        "action": dict(vector),
        "observation.state": dict(vector),
        **{f"observation.images.{camera}": dict(image) for camera in CAMERAS},
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env", default=str(REPO_ROOT / "envs" / "so101_tabletop"), help="Folder holding env.py")
    parser.add_argument("--env-kwargs", default="{}", help='JSON for SO101Env, e.g. \'{"episode_length": 1800}\'')
    parser.add_argument("--repo-id", default=DATASET_NAME, help="Dataset id; <hf_user>/<name> to push it")
    parser.add_argument("--root", default=None, help=f"Dataset folder (default: {DATASETS_DIR}/<name>)")
    parser.add_argument("--task", default=None, help="Use this one instruction instead of the varied ones")
    parser.add_argument("--num-episodes", type=int, default=50, help="Successful episodes to save in this run")
    parser.add_argument("--max-tries", type=int, default=None, help="Episodes to attempt (default: 3x)")
    parser.add_argument("--max-attempts", type=int, default=8, help="Pick attempts per episode")
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed of the first episode's reset (default: 0, or the first unused one with --resume)",
    )
    parser.add_argument("--resume", action="store_true", help="Append episodes to an existing dataset")
    parser.add_argument("--recovery", action="store_true", help="Record recoveries from off-course starts")
    parser.add_argument("--push-to-hub", action="store_true", help="Upload the dataset when done")
    parser.add_argument("--private", action="store_true", help="Make the uploaded dataset private")
    parser.add_argument("--display", action="store_true", help="Stream cameras and joints to Rerun")
    args = parser.parse_args()
    if args.push_to_hub and "/" not in args.repo_id:
        parser.error("--push-to-hub needs --repo-id <hf_user>/<name>")
    return args


def main() -> None:
    args = parse_args()
    init_logging()
    envmod = load_env_module(Path(args.env))
    env = envmod.SO101Env(**{**envmod.DEFAULTS, **json.loads(args.env_kwargs)})
    root = Path(args.root) if args.root else DATASETS_DIR / args.repo_id.split("/")[-1]
    # A resumed run must continue from unused seeds or it would record the same episodes again.
    seed_file = root / "meta" / "scripted_collect.json"
    first_seed = args.seed or 0
    if args.resume and args.seed is None:
        if not seed_file.is_file():
            raise SystemExit(f"{seed_file} is missing: pass --seed with a value past the seeds already used")
        first_seed = json.loads(seed_file.read_text())["next_seed"]
    threads = 4 * len(CAMERAS)
    if args.resume:
        dataset = LeRobotDataset.resume(args.repo_id, root=root, image_writer_threads=threads)
    else:
        dataset = LeRobotDataset.create(
            args.repo_id,
            FPS,
            root=root,
            robot_type="so_follower",
            features=dataset_features(env.height, env.width),
            use_videos=True,
            image_writer_threads=threads,
        )
    if args.display:
        init_visualization("rerun", session_name="so101_scripted_collect")

    # On SIGTERM (Slurm's time limit), finish the episode and finalize, or the parquet files are unreadable.
    stop = False

    def request_stop(*_) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, request_stop)

    def record(obs: dict, action: np.ndarray) -> None:
        dataset.add_frame(
            {
                "observation.state": obs["agent_pos"].astype(np.float32),
                **{f"observation.images.{camera}": obs["pixels"][camera] for camera in CAMERAS},
                "action": action,
                "task": task,
            }
        )
        if args.display:
            log_visualization_data(
                "rerun",
                observation={**dict(zip(JOINT_NAMES, obs["agent_pos"].tolist())), **obs["pixels"]},
                action=dict(zip(JOINT_NAMES, action.tolist())),
            )

    max_tries = args.max_tries or 3 * args.num_episodes
    saved = 0
    try:
        with VideoEncodingManager(dataset):
            for attempt in range(max_tries):
                if saved >= args.num_episodes or stop:
                    break
                seed = first_seed + attempt
                task = args.task or episode_task(dataset.num_episodes)
                obs, _ = env.reset(seed=seed)
                expert = Expert(env, envmod, obs, np.random.default_rng(seed), record, args.max_attempts)
                logging.info("Episode try %d (seed %d), %d/%d saved", attempt, seed, saved, args.num_episodes)
                logging.info("  task: %s", task)
                try:
                    if args.recovery:
                        expert.run_recovery()
                    else:
                        expert.run()
                except EpisodeOver:
                    pass
                if expert.success:
                    dataset.save_episode()
                    saved += 1
                    logging.info("  saved: %d frames (%.1f s)", expert.steps, expert.steps / FPS)
                else:
                    dataset.clear_episode_buffer()
                    logging.info("  discarded after %d frames: %s", expert.steps, "cube not placed" if args.recovery else "not all cubes in the box")
                seed_file.write_text(json.dumps({"next_seed": seed + 1}))
    finally:
        dataset.finalize()
        env.close()
        if args.display:
            shutdown_visualization("rerun")

    logging.info("Saved %d episodes to %s (%d in total)", saved, dataset.root, dataset.num_episodes)
    if saved < args.num_episodes:
        logging.warning("Stopped short of the %d requested episodes; continue with --resume", args.num_episodes)
    if args.push_to_hub and dataset.num_episodes > 0:
        dataset.push_to_hub(private=args.private)


if __name__ == "__main__":
    main()
