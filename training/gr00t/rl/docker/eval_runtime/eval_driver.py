"""RLinf evaluation with terminal S3 results; uses the pinned runner's public methods."""
import os
import eval_contract as contract


def evaluate(cfg):
    from rlinf.config import validate_cfg
    from rlinf.runners.embodied_eval_runner import EmbodiedEvalRunner
    from rlinf.scheduler import Cluster
    from rlinf.utils.placement import HybridComponentPlacement
    from rlinf.workers.env.env_worker import EnvWorker
    from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker
    from gr00t_eval_ext import SOURCE_TASK_IDS, STAGE_TASK_IDS, validate_stage

    req = contract.from_env() if os.getenv("EVAL_RUN_ID") else None
    cfg.runner.only_eval = True
    if cfg.env.eval.init_params.id in SOURCE_TASK_IDS:
        cfg.env.eval.init_params.id += "-Stage"
    if cfg.env.eval.init_params.id not in STAGE_TASK_IDS:
        raise ValueError("explicit stage selection supports the G1/Dex3 trocar task only")
    validate_stage(cfg.env.eval.init_params.success_stage)
    if cfg.rollout.pipeline_stage_num != 1:
        raise ValueError("this eval profile requires rollout.pipeline_stage_num=1")
    cfg = validate_cfg(cfg)
    if req:
        if (cfg.env.eval.init_params.success_stage != req["stage"]
                or cfg.env.eval.total_num_envs != req["n"]
                or cfg.algorithm.eval_rollout_epoch != 1
                or not cfg.env.eval.ignore_terminations
                or (cfg.runner.get("ckpt_path") or cfg.rollout.model.model_path) != req["payload_path"]):
            raise ValueError("resolved Hydra config does not match the evaluation request")
        existing = contract.read(contract.client(os.environ["AWS_REGION"]),
                                 os.environ["EVAL_RESULTS_BUCKET"], os.environ["EVAL_BUCKET_OWNER"], req)
        if existing:
            if existing["status"] != "succeeded":
                raise RuntimeError(existing["error"])
            return
    cluster = Cluster(cluster_cfg=cfg.cluster)
    placement = HybridComponentPlacement(cfg, cluster)
    rollout = MultiStepRolloutWorker.create_group(cfg).launch(
        cluster, name=cfg.rollout.group_name, placement_strategy=placement.get_strategy("rollout"))
    env = EnvWorker.create_group(cfg).launch(
        cluster, name=cfg.env.group_name, placement_strategy=placement.get_strategy("env"))
    runner = EmbodiedEvalRunner(cfg=cfg, rollout=rollout, env=env)
    runner.init_workers()
    metrics = runner.evaluate()
    logged = {f"eval/{key}": value for key, value in metrics.items()}
    runner.logger.info(logged)
    runner.metric_logger.log(step=0, data=logged)
    runner.metric_logger.finish()
    if req:
        contract.publish_from_env(contract.result(req, metrics=metrics))


def main():
    import hydra
    import torch.multiprocessing as mp
    mp.set_start_method("spawn", force=True)
    # The entrypoint supplies absolute --config-path and --config-name.
    hydra.main(version_base="1.1", config_path=None, config_name=None)(evaluate)()


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        if isinstance(exc, SystemExit) and exc.code in (None, 0):
            raise
        if os.getenv("EVAL_RUN_ID"):
            contract.publish_from_env(contract.result(contract.from_env(), error=f"{type(exc).__name__}: {exc}"))
        raise
