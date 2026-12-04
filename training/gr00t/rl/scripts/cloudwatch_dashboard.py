"""Build or apply the GR00T CloudWatch operator dashboard from run metadata."""
import argparse
import json
from pathlib import Path
import re

from cloudwatch_monitor import aws_clients, load_config

OWNER = "[gr00t-rl-operator-dashboard-v1]: https://aws.amazon.com/cloudwatch/"
LEGACY_OWNER = "<!-- gr00t-rl-operator-dashboard-v1 -->"


def quote(value):
    if not isinstance(value, str) or any(c in value for c in ("'", "\n", "\r", "\\")):
        raise ValueError("Unsafe Logs Insights identifier")
    return "'" + value + "'"


def series(item):
    metric = item["metric"]
    row = [metric["Namespace"], metric["MetricName"]]
    for dimension in metric["Dimensions"]:
        row.extend([dimension["Name"], dimension["Value"]])
    row.append({"label": item["label"]})
    return row


def build_dashboard(config):
    region = config["region"]
    source = "SOURCE " + quote(config["log_group"])
    run = quote(config["run_id"])
    base = source + "\n| filter @logStream = " + run + " and RunId = " + run
    widgets = []

    def text(markdown, y, height=2):
        widgets.append({"type": "text", "x": 0, "y": y, "width": 24, "height": height,
                        "properties": {"markdown": markdown}})

    def logs(title, query, index, view="timeSeries"):
        widgets.append({
            "type": "log", "x": (index % 3) * 8, "y": 2 + (index // 3) * 6,
            "width": 8, "height": 6,
            "properties": {"region": region, "title": title, "query": query, "view": view},
        })

    def scalar(title, field, alias, index, factor=1):
        logs(title, base + '\n| filter RecordType = "training"'
             + f"\n| stats max({field})"
             + (f" * {factor}" if factor != 1 else "")
             + f" as {alias} by bin(1m)", index)

    def native(title, items, index, percent=False):
        if not items:
            widgets.append({
                "type": "text", "x": (index % 3) * 8, "y": 2 + (index // 3) * 6,
                "width": 8, "height": 6,
                "properties": {"markdown": f"### {title}\nNo matching metric series configured. "
                               "Run metric discovery after the cluster emits Container Insights data."},
            })
            return
        properties = {
            "region": region, "title": title, "view": "timeSeries", "stacked": False,
            "period": 60, "stat": "Average", "metrics": [series(x) for x in items],
            "legend": {"position": "bottom"},
        }
        if percent:
            properties["yAxis"] = {"left": {"min": 0, "max": 100}}
        if index == 0 and config.get("annotations"):
            properties["annotations"] = {"vertical": config["annotations"]}
        widgets.append({
            "type": "metric", "x": (index % 3) * 8, "y": 2 + (index // 3) * 6,
            "width": 8, "height": 6, "properties": properties,
        })

    all_metrics = config.get("native_metrics", [])
    gpu = [x for x in all_metrics if x["metric"]["MetricName"] == "node_gpu_utilization"]
    gpu_zero = [x for x in gpu if any(d["Name"] == "GpuDevice" and d["Value"] == "nvidia0"
                                    for d in x["metric"]["Dimensions"])]
    memory = [x for x in all_metrics if x["metric"]["MetricName"] == "node_gpu_memory_utilization"]
    network = [x for x in all_metrics if x["metric"]["MetricName"] == "node_network_total_bytes"]
    label = config.get("display_name", "GR00T heterogeneous post-training")
    if any(x in label for x in ("\n", "\r", "<", ">")):
        raise ValueError("display_name must be plain one-line text")
    text(f"## {label}\n"
         "Compare rollout supply, learner activity, communication, policy outcomes and checkpoint protection. "
         "GPU 0 is shown per node in the overview; all learner devices appear below. "
         "Missing samples remain gaps. Training return describes the configured training task."
         f"\n\n{OWNER}", 0)
    native("Fleet activity | GPU 0 per node (%)", gpu_zero, 0, percent=True)
    scalar("Simulation supply | trajectories / collection minute",
           "TrajectoriesPerCollectionSecond", "trajectories_per_minute", 1, factor=60)
    scalar("Communication | weight synchronization (seconds)",
           "WeightSyncSeconds", "weight_sync_seconds", 2)
    scalar("Policy outcome | mean training episode return", "TrainingReturn", "episode_return", 3)
    logs("Protection | checkpoint files verified in S3",
         base + '\n| filter RecordType = "checkpoint"'
         + "\n| fields ExportVerifiedStep as step, ExportVerifiedFiles as files,"
         + " ObservedAt as verified_at\n| sort @timestamp desc\n| limit 10", 4, "table")
    filesystem = config.get("filesystem_id")
    if filesystem:
        native("Protection | oldest FSx export request (seconds)", [{
            "metric": {"Namespace": "AWS/FSx", "MetricName": "AgeOfOldestQueuedMessage",
                       "Dimensions": [{"Name": "FileSystemId", "Value": filesystem},
                                      {"Name": "Publisher", "Value": "AutoExport"}]},
            "label": "Auto-export queue age",
        }], 5)
        widgets[-1]["properties"]["stat"] = "Maximum"
    else:
        native("Protection | FSx export queue", [], 5)
    native("Learner GPU utilization | all devices (%)",
           [x for x in gpu if x["role"] == "learner"], 6, percent=True)
    native("GPU framebuffer memory used (%)", memory, 7, percent=True)
    native("Node network traffic | Container Insights", network, 8)
    scalar("Progress | complete PPO iteration (seconds)", "PpoStepSeconds", "ppo_step_seconds", 9)
    scalar("Policy outcome | training success_once (%)", "TrainingSuccessOncePercent", "training_success_percent", 10)
    path = config.get("run_dir", "")
    message = "log"
    if path:
        message = f"replace(log, {quote(path.rstrip('/') + '/')}, '<run>/')"
    if config.get("head_pods"):
        log_scope = "\n| filter kubernetes.pod_name in [" + ",".join(quote(x) for x in config["head_pods"]) + "]"
    elif config.get("head_log_streams"):
        log_scope = "\n| filter @logStream in [" + ",".join(quote(x) for x in config["head_log_streams"]) + "]"
    else:
        log_scope = f"\n| filter log like /{re.escape(config['run_id'])}/"
    logs("Checkpoint, restart and completion events",
         "SOURCE " + quote(config["native_log_group"])
         + "\n| filter log like /Resuming training from checkpoint directory|Saving checkpoint|TRAINING_PROCESS_EXIT|Training finished/"
         + log_scope
         + f"\n| fields @timestamp, {message} as message\n| sort @timestamp asc\n| limit 30", 11, "table")
    text("**How to read this dashboard.** Overview trajectory rate is per collection minute "
         "(60 x logged count / collection seconds); it is not simulation frames per second. PPO iteration time includes "
         "rollout, learning and checkpoint/evaluation work. The timers are not disjoint phases. "
         "S3 verification matches weights, distributed metadata and every recorded shard by file size; "
         "export queue age alone does not establish checkpoint completeness. "
         "Application curves show the maximum logged value per minute; native GPU curves use one-minute averages. "
         "Training success uses the environment's configured threshold, not a four-stage evaluation. "
         "Use a consistent evaluation protocol to judge policy improvement.", 26, 3)
    return {
        "start": config.get("start", "-PT3H"),
        **({"end": config["end"]} if config.get("end") else {}),
        "periodOverride": "inherit", "widgets": widgets,
    }


def discover_metrics(config, cloudwatch):
    """Discover only explicitly bound node identities, never another run's fleet."""
    roles = config.get("node_roles", {})
    if not roles:
        raise ValueError("node_roles must bind observed node names to learner/rollout")
    items = []
    for name in ("node_gpu_utilization", "node_gpu_memory_utilization", "node_network_total_bytes"):
        for page in cloudwatch.get_paginator("list_metrics").paginate(
            Namespace="ContainerInsights", MetricName=name,
            Dimensions=[{"Name": "ClusterName", "Value": config["cluster_name"]}],
        ):
            for metric in page.get("Metrics", []):
                dims = {x["Name"]: x["Value"] for x in metric["Dimensions"]}
                node = dims.get("NodeName")
                if node not in roles:
                    continue
                if name.startswith("node_gpu_") and "GpuDevice" not in dims:
                    continue
                if name == "node_network_total_bytes" and "InstanceId" not in dims:
                    continue
                role = roles[node]["role"]
                alias = roles[node]["label"]
                gpu = dims.get("GpuDevice", "").replace("nvidia", "GPU ")
                items.append({"role": role, "label": f"{alias} {gpu}".strip(), "metric": metric})
    return sorted(items, key=lambda x: (x["role"], x["label"], x["metric"]["MetricName"]))


def apply_dashboard(config, body, cloudwatch, replace=False):
    from botocore.exceptions import ClientError
    name = config["dashboard_name"]
    try:
        existing = cloudwatch.get_dashboard(DashboardName=name)
    except ClientError as error:
        if error.response["Error"]["Code"] not in ("ResourceNotFound", "DashboardNotFoundError"):
            raise
        existing = None
    if existing:
        old = json.loads(existing["DashboardBody"])
        if not any(any(marker in x.get("properties", {}).get("markdown", "")
                       for marker in (OWNER, LEGACY_OWNER)) for x in old.get("widgets", [])):
            raise ValueError("Refusing to overwrite a dashboard not owned by this sample")
        if old != body and not replace:
            raise ValueError("Dashboard exists with different inputs; review and use --replace")
    result = cloudwatch.put_dashboard(DashboardName=name, DashboardBody=json.dumps(body))
    if result.get("DashboardValidationMessages"):
        raise RuntimeError(json.dumps(result["DashboardValidationMessages"]))
    returned = json.loads(cloudwatch.get_dashboard(DashboardName=name)["DashboardBody"])
    if returned != body:
        raise RuntimeError("Dashboard read-back differs from the reviewed definition")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True, help="Reviewed dashboard JSON")
    parser.add_argument("--discover", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--replace", action="store_true")
    parser.add_argument("--expected-account")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    clients = aws_clients(config, args.expected_account) if args.execute or args.discover else {}
    if args.discover:
        config["native_metrics"] = discover_metrics(config, clients["cloudwatch"])
        Path(args.config).write_text(json.dumps(config, indent=2) + "\n")
    body = build_dashboard(config)
    Path(args.output).write_text(json.dumps(body, indent=2) + "\n")
    if args.execute:
        apply_dashboard(config, body, clients["cloudwatch"], args.replace)
        print("Dashboard applied and read-back verified:", config["dashboard_name"])
    else:
        print("Dashboard preview:", args.output)


if __name__ == "__main__":
    main()
