"""A reduced, virtual flapping-flight model for the local FlyGym laboratory.

NeuroMechFly meshes, articulated legs and feet, two 3-axis wing pivots and
a free thorax are integrated by MuJoCo. A cycle-averaged wing model and a
synthetic stabilizing reflex replace the missing flight motor network.
This is not a measurement of living animals, a CFD model or a validated
physiological model. Inputs are dimensionless virtual neural drives.

The sinusoidal stroke is an idealization, as in
https://doi.org/10.1038/s41467-018-05708-1 . The numerical gains, effective
force coefficient and stroke commands are engineering assumptions.
"""
from collections import deque
import math
from types import SimpleNamespace

import mujoco as mj
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from flygym.anatomy import ContactBodiesPreset, LEGS
from flygym.compose import FlatGroundWorld
from flygym.utils.math import Rotation3D
from flygym_demo.complex_terrain import PreprogrammedSteps, make_locomotion_fly


# FlyGym uses mm, g and s, hence force in microNewtons.
DT = .0001
CYCLE = 46
WING_HZ = 1. / (DT*CYCLE)
RHO = 1.2e-6  # grams per cubic millimetre
CL_EFFECTIVE = 2.
MAX_HEIGHT_MM = 10.
MAX_VELOCITY_MM_S = 35.
MAX_YAW_RATE_DEG_S = 220.


def _shape_moment(model):
    """Estimate integral of spanwise r^2 dA (mm^4) from the actual left wing mesh."""
    i = model.geom("flight/l_wing").id
    mesh = model.geom_dataid[i]
    begin = model.mesh_vertadr[mesh]
    xyz = model.mesh_vert[begin:begin+model.mesh_vertnum[mesh]]
    rot = Rotation.from_quat(np.roll(model.geom_quat[i], -1)).as_matrix()
    xy = (xyz @ rot.T + model.geom_pos[i])[:, :2]
    v = xy[ConvexHull(xy).vertices]
    u = np.roll(v, 1, axis=0)
    cross = v[:, 1]*u[:, 0] - u[:, 1]*v[:, 0]
    return float(abs((cross*(u[:, 1]**2 + u[:, 1]*v[:, 1] + v[:, 1]**2)).sum()/12))


def _build():
    fly = make_locomotion_fly(name="flight", add_adhesion=False, colorize=True)
    world = FlatGroundWorld()
    world.add_fly(fly, [0,0,1.25], Rotation3D("quat", [1,0,0,0]),
                  bodysegs_with_ground_contact=ContactBodiesPreset.TIBIA_TARSUS_ONLY,
                  add_ground_contact_sensors=False)
    spec = world.mjcf_root
    # The stock walking preset fuses wing bodies into the thorax. Re-open
    # their anatomical roots as three hinges before MuJoCo compiles the model.
    for side in "lr":
        wing = spec.body(f"flight/{side}_wing")
        wing.quat = [1.,0.,0.,0.]
        for axis, vector, damping in (("sweep",[0,0,1],.019),
                                      ("elevation",[1,0,0],.019),
                                      ("feather",[0,1,0],.0011)):
            wing.add_joint(name=f"{side}_{axis}", type=mj.mjtJoint.mjJNT_HINGE,
                           axis=vector, damping=damping)
    key = spec.key("neutral")
    old = list(key.qpos)
    key.qpos = old[:7] + [1.73,.03,-.07,-1.73,-.03,.07] + old[7:]
    m,d = world.compile()
    m.opt.timestep = DT
    mj.mj_resetDataKeyframe(m,d,0)
    # Set the initial condition once. All subsequent motion comes from mj_step.
    d.qpos[:3] = [0.,0.,1.35]
    order = fly.get_actuated_jointdofs_order("position")
    d.ctrl[:] = PreprogrammedSteps().default_pose_by_dof_order(order)
    mj.mj_forward(m,d)
    return m,d,[f"{j.child.name}.{j.axis.value}" for j in order]


class FlightBody:
    """Normalized altitude, forward speed, signed turning rate -> dynamic flight."""
    def __init__(self,seed=3,*,hold_position=False):
        m,d,self.joint_names = _build()
        self.sim = SimpleNamespace(mj_model=m, mj_data=d, timestep=DT)
        self.root = m.body("flight/c_thorax").id
        self.leg_names = list(LEGS)
        self._feet = [m.body(f"flight/{leg}_tarsus5").id for leg in LEGS]
        self._legs = m.jnt_qposadr[m.actuator_trnid[:,0]]
        self._wing_q = m.jnt_qposadr[[m.joint(f"{s}_{a}").id for s in "lr"
                                       for a in ("sweep","elevation","feather")]]
        if self._wing_q.tolist()!=list(range(7,13)):
            raise RuntimeError("Unexpected FlyGym joint ordering")
        self._mass = float(m.body_mass.sum())
        self._g = float(-m.opt.gravity[2])
        self.wing_moment_mm4 = _shape_moment(m)
        self._factor = .5*RHO*CL_EFFECTIVE*self.wing_moment_mm4
        self._phase = float(np.random.default_rng(seed).uniform(0,2*math.pi))
        self._deployment = self._amplitude = self._lift = 0.
        self._omega2 = deque([0.]*CYCLE,maxlen=CYCLE)
        self._wing_rates = np.zeros((CYCLE,2))
        self._sum = 0.
        self._force = np.zeros(3)
        self._torque = np.zeros(3)
        self._motor_gain = np.array([65.,65.,3.5]*2)
        self._target = d.qpos[7:13].copy()
        for _ in range(1800):
            d.qfrc_applied[6:12] = self._motor_gain*(self._target-d.qpos[7:13])
            mj.mj_step(m,d)
        mj.mj_forward(m,d)
        self.ground_z = float(d.xpos[self.root,2])
        self._ground_com = float(d.subtree_com[self.root,2])
        self._anchor = d.subtree_com[self.root,:2].copy() if hold_position else None
        self._active = False
        self._vertical_bias = 0.
        self._heading = math.radians(self.pose()[3])
        self._step = 0

    def pose(self):
        d = self.sim.mj_data
        mat = d.xmat[self.root]
        return np.array([*d.xpos[self.root],math.degrees(math.atan2(mat[3],mat[0]))])

    def sample(self):
        """Snapshot. wing_hz is the servo rhythm; RMS is measured from hinge motion."""
        m,d = self.sim.mj_model,self.sim.mj_data
        mj.mj_subtreeVel(m,d)
        return dict(wing_rad=d.qpos[7:13].reshape(2,3).copy(),
                    wing_hz=np.float64(WING_HZ if self._amplitude>.01 else 0.),
                    wing_sweep_rms_rad_s=np.sqrt(np.mean(self._wing_rates**2,axis=0)),
                    ground_contacts=np.int32(sum(
                        m.geom_bodyid[c.geom1]==0 or m.geom_bodyid[c.geom2]==0
                        for c in d.contact[:d.ncon])),
                    velocity_mm_s=d.subtree_linvel[self.root].copy(),
                    force=self._force.copy(),joints_rad=d.qpos[self._legs].copy(),
                    foot_z_mm=d.xpos[self._feet,2].copy())

    def _regulate(self,cmd):
        """Air-relative velocity and attitude feedback, slower than the hinge servos."""
        m,d = self.sim.mj_model,self.sim.mj_data
        mj.mj_subtreeVel(m,d)
        v = d.subtree_linvel[self.root]
        h = float(d.subtree_com[self.root,2]-self._ground_com)
        if cmd[0]>0:
            self._active = True
        elif h < .2 and v[2] < 1.:
            self._active = False
        self._deployment = max(0.,min(1.,self._deployment + (.025 if self._active else -.025)))
        dz = (MAX_HEIGHT_MM*cmd[0] if cmd[0]>0 else -.75)-h
        vz = max(-27., min(35.,18.*dz))
        if self._active and self._amplitude>.1:
            self._vertical_bias = max(-1300.,min(1300.,self._vertical_bias + .65*(vz-v[2])))
        elif not self._active:
            self._vertical_bias = 0.
        az = max(-2600.,min(2250.,(vz-v[2])*65.+self._vertical_bias))
        if self._active and self._deployment>.95:
            # A sinusoidal stroke with peak angle A has mean square speed
            # (A * omega)^2 / 2 per wing, and the model contains two wings.
            self._amplitude = math.sqrt(self._mass*(self._g+az)/self._factor)/(2*math.pi*WING_HZ)
        else:
            self._amplitude = 0.
        rot = d.xmat[self.root].reshape(3,3)
        horiz = rot[:2,0]
        desired = MAX_VELOCITY_MM_S*cmd[1] if self._active else 0.
        target_xy = desired*horiz
        if self._anchor is not None and self._active:
            # Cancel slow drift using a horizontal velocity correction. Only
            # the measured wing-generated lift can supply the restoring force.
            target_xy += np.clip(5.*(self._anchor-d.subtree_com[self.root,:2]),-3.,3.)
        axy = np.clip(30.*(target_xy-v[:2]),-1400.,1400.)
        normal = np.array([*axy,self._g+az])
        self._force[:] = normal*(self._lift / np.linalg.norm(normal))
        # Equivalent moment of differential left/right wing loading. Its
        # authority vanishes with actual lift. No imposed root velocity.
        axis = rot.T @ (normal / np.linalg.norm(normal))
        omega = d.qvel[3:6]
        target_rate = math.radians(MAX_YAW_RATE_DEG_S)*cmd[2]
        heading = math.atan2(rot[1,0],rot[0,0])
        if self._active:
            self._heading += target_rate*5*DT
        else:
            self._heading = heading
        error = math.remainder(self._heading-heading,2*math.pi)
        moment = np.array([-.00024*(4200.*axis[1]+110.*omega[0]),
                            .00064*(4200.*axis[0]-110.*omega[1]),
                            .0006*(1100.*error+55.*(target_rate-omega[2]))])
        self._torque[:] = rot @ np.clip(moment,-.25*self._lift,.25*self._lift)

    def tick(self,drive,seconds):
        """Advance MuJoCo using wing servos and aerodynamic loads only.

        The three setpoints span 0–10 mm above rest, 0–35 mm/s along the
        current body heading and −220 to +220 degrees/s. Zero lift signals
        a controlled descent followed by physical ground contact.
        """
        cmd = np.asarray(drive,dtype=float)
        if (cmd.shape!=(3,) or not np.isfinite(cmd).all() or not
                (0<=cmd[0]<=1 and 0<=cmd[1]<=1 and -1<=cmd[2]<=1)):
            raise ValueError("Expected altitude and speed in [0,1], steering in [-1,1]")
        n = round(seconds/DT)
        if n<=0 or not math.isclose(n*DT,seconds,abs_tol=1e-10):
            raise ValueError("Invalid flight duration")
        m,d = self.sim.mj_model,self.sim.mj_data
        for _ in range(n):
            if self._step%5==0:
                self._regulate(cmd)
            self._step += 1
            self._phase = (self._phase+2*math.pi/CYCLE)%(2*math.pi)
            sine,cosine = math.sin(self._phase),math.cos(self._phase)
            sweep = 1.73 - 1.85*self._deployment + self._amplitude*sine
            elevation = .03 + self._deployment*.08*sine*cosine
            feather = -.07 + self._amplitude*.59*cosine
            self._target[:3] = [sweep,elevation,feather]
            self._target[3:] = -self._target[:3]
            d.qfrc_applied[:] = 0
            d.qfrc_applied[6:12] = self._motor_gain*(self._target-d.qpos[7:13])
            mj.mj_applyFT(m,d,self._force,self._torque,d.subtree_com[self.root],self.root,
                          d.qfrc_applied)
            mj.mj_step(m,d)
            self._wing_rates[self._step%CYCLE] = d.qvel[6:10:3]
            value = float(d.qvel[6]**2+d.qvel[9]**2)
            self._sum += value-self._omega2[0]
            self._omega2.append(value)
            self._lift = self._factor*max(0.,self._sum/CYCLE)
        mj.mj_forward(m,d)
        out = self.pose()
        if not np.isfinite(out).all() or out[2]<.3 or out[2]>20:
            raise ArithmeticError(f"Flight envelope exceeded: {out}")
        return out
