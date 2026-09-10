"""Per-process stage selection for the pinned i4h G1/Dex3 environment."""
import queue
import time

_registered = False
SOURCE_TASK_IDS = ("Isaac-Assemble-Trocar-G129-Dex3-Joint", "Isaac-Assemble-Trocar-G129-Dex3-Joint-Eval")
# RLinf logs extension-load errors and continues. Unique IDs prevent fallback to
# the original stage-4 environment if this registration fails.
STAGE_TASK_IDS = {source + "-Stage": source for source in SOURCE_TASK_IDS}


def validate_stage(stage):
    if type(stage) is not int or stage not in range(1, 5):
        raise ValueError("success_stage must be an integer in 1..4")
    return stage


def stage_config(cfg, stage, num_envs):
    validate_stage(stage)
    cfg.scene.num_envs = num_envs
    term = cfg.terminations.task_success
    if "success_stage" not in term.params:
        raise ValueError("task config no longer exposes task_success.params.success_stage")
    term.params = {**term.params, "success_stage": stage}
    return cfg


class ProcessQueue:
    """Bound native RLinf queue waits and surface a crashed simulator child."""
    def __init__(self, responses, process, timeout=900):
        self.responses, self.process, self.timeout = responses, process, timeout
        self._applied_stage = None

    def get(self):
        self._applied_stage = None
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            try:
                response = self.responses.get(timeout=1)
                if isinstance(response, (tuple, list)) and len(response) == 5:
                    self._applied_stage = response[4].get("gr00t_applied_stage")
                return response
            except queue.Empty:
                if not self.process.is_alive():
                    raise RuntimeError(f"IsaacLab subprocess exited with code {self.process.exitcode}; inspect simulator traceback")
        raise TimeoutError(f"IsaacLab subprocess did not respond within {self.timeout}s")

    def take_applied_stage(self):
        # Native IsaaclabBaseEnv.step discards the simulator's info dict before
        # _record_metrics. Keep evidence here and consume it once per step.
        stage, self._applied_stage = self._applied_stage, None
        return stage


class ObservedStageEnv:
    """Attach the simulator's actual termination-manager stage to step responses."""
    def __init__(self, env, expected_stage):
        self.env = env
        self.expected_stage = expected_stage
        self.applied_stage()

    def __getattr__(self, name):
        return getattr(self.env, name)

    def applied_stage(self):
        applied = self.env.termination_manager.get_term_cfg("task_success").params["success_stage"]
        validate_stage(applied)
        if applied != self.expected_stage:
            raise ValueError(f"simulator applied stage {applied}, expected {self.expected_stage}")
        return applied

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return obs, reward, terminated, truncated, {**info, "gr00t_applied_stage": self.applied_stage()}


def stage_environment(base, registry_id):
    class StageEnvironment(base):
        def __init__(self, cfg, *args, **kwargs):
            validate_stage(cfg.init_params.success_stage)
            super().__init__(cfg, *args, **kwargs)

        def _init_isaaclab_env(self):
            from rlinf.envs.isaaclab.venv import SubProcIsaacLabEnv
            self.env = SubProcIsaacLabEnv(self._make_env_function())
            process = self.env.isaac_lab_process
            # Replace only the parent's queue reader after the native child starts.
            # The child keeps the original Queue and native tensor transport.
            self.env.obs_queue = ProcessQueue(self.env.obs_queue, process)
            try:
                self.env.reset(seed=self.seed)
            except BaseException:
                process.terminate()
                process.join(timeout=5)
                raise

        def _record_metrics(self, step_reward, terminations, infos):
            import torch
            applied = self.env.obs_queue.take_applied_stage()
            if applied != self.cfg.init_params.success_stage:
                raise ValueError(f"missing or incorrect simulator stage evidence: {applied}")
            infos = super()._record_metrics(step_reward, terminations, infos)
            infos["episode"]["applied_success_stage"] = torch.full_like(infos["episode"]["return"], float(applied))
            return infos

        def _make_env_function(self):
            def make_env():
                from isaaclab.app import AppLauncher
                sim_app = AppLauncher(headless=True, enable_cameras=True).app
                try:
                    import gymnasium as gym
                    import simulation.tasks.assemble_trocar  # noqa: F401
                    from isaaclab_tasks.utils import load_cfg_from_registry
                    cfg = load_cfg_from_registry(registry_id, "env_cfg_entry_point")
                    stage_config(cfg, self.cfg.init_params.success_stage, self.cfg.init_params.num_envs)
                    env = gym.make(registry_id, cfg=cfg, render_mode="rgb_array").unwrapped
                    return ObservedStageEnv(env, self.cfg.init_params.success_stage), sim_app
                except BaseException:
                    sim_app.close()
                    raise
            return make_env
    return StageEnvironment


def register():
    global _registered
    if _registered:
        return
    import rlinf_ext
    from rlinf.envs.isaaclab import REGISTER_ISAACLAB_ENVS
    rlinf_ext.register()
    aliases = {alias: stage_environment(REGISTER_ISAACLAB_ENVS[source], source)
               for alias, source in STAGE_TASK_IDS.items()}
    REGISTER_ISAACLAB_ENVS.update(aliases)
    _registered = True
