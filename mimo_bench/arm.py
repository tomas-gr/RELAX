"""Brazo derecho de MIMo (escena Reach) visto como un mapa ángulos → posición de la mano.

Es el análogo de `planar_arm.PlanarArm` en MIMo. Ofrece:

- cinemática directa exacta (MuJoCo), usada como referencia física para evaluar;
- normalización de ángulos a [-1, 1] según los límites articulares;
- muestreo de posturas (uniforme sin colisiones, uniforme crudo o "motor babbling");
- alcance físico: MIMo lleva el brazo a una postura con un controlador PID.

En la escena Reach la gravedad es cero, el torso está fijo y solo se mueve el brazo
derecho. Las posiciones se expresan en metros,
con origen en el hombro y en el marco del cuerpo padre del hombro (`chest`), así
dependen solo de las articulaciones del brazo: ni la posición de MIMo en el mundo ni
el torso (p. ej. `chest_rot`, que en la simulación física se desvía ~0.3 rad) las afectan.
"""

import gymnasium as gym
import mujoco
import numpy as np

import mimoEnv  # noqa: F401  (registra los entornos MIMo en gymnasium)

ARM4 = ("robot:right_shoulder_horizontal", "robot:right_shoulder_ad_ab",
        "robot:right_shoulder_rotation", "robot:right_elbow")
"""Hombro (3 GDL) + codo: suficientes para ubicar la mano en 3D, con redundancia."""


class MimoArm:
    """Envoltorio mínimo sobre `MIMoReach-v0` para un subconjunto de articulaciones.

    Las articulaciones no seleccionadas (muñeca, dedos) quedan en la postura de reposo,
    de modo que la posición del efector es función exclusiva de los ángulos elegidos.
    """

    def __init__(self, joints=ARM4, effector="right_hand", frame_body=None, seed=0):
        self.env = gym.make("MIMoReach-v0")
        self.env.reset(seed=seed)
        self.sim = self.env.unwrapped
        m = self.model = self.sim.model
        self.joints = tuple(joints)
        self.effector = effector
        self.joint_ids = np.array([m.joint(name).id for name in self.joints])
        if not m.jnt_limited[self.joint_ids].all():
            raise ValueError("Todas las articulaciones deben tener límites")
        self.qpos_adr = m.jnt_qposadr[self.joint_ids]
        self.dof_adr = m.jnt_dofadr[self.joint_ids]
        self.low, self.high = m.jnt_range[self.joint_ids].T.copy()
        # Índice de la acción (en el espacio de acciones del entorno) de cada articulación.
        actuated = {m.actuator_trnid[a, 0]: i for i, a in enumerate(self.sim.mimo_actuators)}
        missing = [n for n, j in zip(self.joints, self.joint_ids) if j not in actuated]
        if missing:
            raise ValueError(f"Articulaciones sin actuador en Reach: {missing}")
        self.action_idx = np.array([actuated[j] for j in self.joint_ids])
        self.origin_body = m.jnt_bodyid[self.joint_ids[0]]
        # Marco de referencia: por defecto, el cuerpo padre de la primera articulación.
        self.frame_body = frame_body or m.body(m.body_parentid[self.origin_body]).name
        self.rest_qpos = self.sim.init_qpos.copy()
        self.rest_angles = self.rest_qpos[self.qpos_adr].copy()
        self._kin = mujoco.MjData(m)  # datos aparte: la cinemática no toca la simulación
        # Cuerpos del brazo (subárbol del primer segmento) para detectar colisiones.
        def in_arm(b):
            while b:
                if b == self.origin_body:
                    return True
                b = m.body_parentid[b]
            return False
        self.arm_bodies = {b for b in range(m.nbody) if in_arm(b)}

    @property
    def n_joints(self):
        return len(self.joints)

    # ---- normalización -------------------------------------------------------------
    def normalize(self, angles):
        """Radianes → [-1, 1] (límite inferior → -1, superior → 1)."""
        return 2 * (np.asarray(angles) - self.low) / (self.high - self.low) - 1

    def denormalize(self, unit):
        """[-1, 1] → radianes."""
        return self.low + (np.asarray(unit) + 1) * (self.high - self.low) / 2

    # ---- cinemática ------------------------------------------------------------------
    def _effector_in_frame(self, data):
        rot = data.body(self.frame_body).xmat.reshape(3, 3)
        return rot.T @ (data.body(self.effector).xpos - data.xpos[self.origin_body])

    def forward(self, angles):
        """Posición exacta del efector (N, 3) en metros para ángulos (N, J) en radianes."""
        angles = np.atleast_2d(np.asarray(angles, dtype=float))
        if angles.shape[1] != self.n_joints:
            raise ValueError(f"Se esperaban {self.n_joints} ángulos por fila")
        out = np.empty((len(angles), 3))
        for i, q in enumerate(angles):
            self._kin.qpos[:] = self.rest_qpos
            self._kin.qpos[self.qpos_adr] = q
            mujoco.mj_kinematics(self.model, self._kin)
            out[i] = self._effector_in_frame(self._kin)
        return out

    # ---- muestreo de posturas ------------------------------------------------------
    def in_collision(self, angles, margin=0.002):
        """¿El brazo en esta postura penetra otra parte del cuerpo más de `margin` metros?

        Se ignoran los contactos del primer segmento (brazo superior): su geometría se
        superpone con el torso por construcción (en reposo penetra 7.6 mm), así que no
        indican una postura imposible. Antebrazo, mano y dedos sí cuentan.
        """
        self._kin.qpos[:] = self.rest_qpos
        self._kin.qpos[self.qpos_adr] = angles
        mujoco.mj_fwdPosition(self.model, self._kin)
        for contact in self._kin.contact[:self._kin.ncon]:
            b1 = self.model.geom_bodyid[contact.geom1]
            b2 = self.model.geom_bodyid[contact.geom2]
            if self.origin_body in (b1, b2) or (b1 in self.arm_bodies) == (b2 in self.arm_bodies):
                continue
            if contact.dist < -margin:
                return True
        return False

    def sample_uniform(self, n, rng, collision_free=True):
        """Ángulos uniformes dentro de los límites articulares.

        Con `collision_free=True` (por defecto) se descartan las posturas en las que el
        brazo atraviesa el cuerpo (~50 % del espacio articular): el resultado es uniforme
        sobre las posturas físicamente posibles. Con False cubre todo el cubo articular,
        incluso posturas imposibles.
        """
        if not collision_free:
            return rng.uniform(self.low, self.high, size=(n, self.n_joints))
        accepted = []
        while sum(len(a) for a in accepted) < n:
            batch = rng.uniform(self.low, self.high, size=(2 * n, self.n_joints))
            accepted.append(batch[[not self.in_collision(q) for q in batch]])
        return np.concatenate(accepted)[:n]

    def sample_babbling(self, n, rng, hold_steps=10):
        """"Motor babbling": acciones aleatorias sostenidas `hold_steps` pasos, con física
        (colisiones incluidas). Registra la postura alcanzada tras cada acción."""
        self.env.reset(seed=int(rng.integers(2**31)))
        action = np.zeros(self.env.action_space.shape)
        samples = np.empty((n, self.n_joints))
        for i in range(n):
            action[:] = 0
            action[self.action_idx] = rng.uniform(-1, 1, self.n_joints)
            for _ in range(hold_steps):
                self.env.step(action)
            samples[i] = self.sim.data.qpos[self.qpos_adr]
        return np.clip(samples, self.low, self.high)

    # ---- alcance físico ------------------------------------------------------------
    def frame_to_world(self, position, data=None):
        """Inversa del marco de `forward`: posición (3,) en el marco del pecho → mundo."""
        data = self.sim.data if data is None else data
        rot = data.body(self.frame_body).xmat.reshape(3, 3)
        return data.xpos[self.origin_body] + rot @ np.asarray(position)

    def reach(self, goal_angles, steps=300, kp=10.0, kd=0.3, ki=50.0, callback=None):
        """MIMo lleva el brazo desde el reposo hasta `goal_angles` (radianes) con un PID
        sobre sus actuadores. Devuelve (ángulos finales, posición real de la mano).

        El término integral compensa los resortes pasivos de los actuadores de MIMo, que
        tiran hacia el reposo (con PD solo, el codo queda ~0.06 rad corto). Con los
        valores por defecto y 300 pasos (3 s simulados), llevar el brazo a una postura
        conocida deja la mano a ~1 mm de su posición cinemática.

        La pelota de la escena se aleja para que no obstaculice. La posición se mide en
        la simulación real (con colisiones y articulaciones no controladas libres), a
        diferencia de `forward`, que es puramente cinemática.

        `callback(step)`, si se da, se llama después de cada paso (p. ej. para dibujar).
        """
        goal = np.clip(np.asarray(goal_angles, dtype=float), self.low, self.high)
        qpos = self.rest_qpos.copy()
        ball = self.model.jnt_qposadr[self.model.joint("target_joint").id]
        qpos[ball] += 5.0  # pelota fuera del alcance
        self.sim.set_state(qpos, np.zeros(self.model.nv))
        data = self.sim.data
        action = np.zeros(self.env.action_space.shape)
        integral = np.zeros(self.n_joints)
        for step in range(steps):
            error = goal - data.qpos[self.qpos_adr]
            integral += error * self.sim.dt
            action[self.action_idx] = np.clip(
                kp * error - kd * data.qvel[self.dof_adr] + ki * integral, -1, 1)
            self.env.step(action)
            if callback is not None:
                callback(step)
        return data.qpos[self.qpos_adr].copy(), self._effector_in_frame(data)

    def close(self):
        self.env.close()
