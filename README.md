# Sample Embodied AI Platform

Reference implementations for training and evaluating embodied AI models on AWS.
The samples cover supervised fine-tuning of NVIDIA Isaac GR00T, reinforcement
learning in simulation, and a GPU workstation for development and evaluation.

## Component overview

| Component | Purpose | Start here |
|---|---|---|
| GR00T supervised fine-tuning | Train N1.5, N1.6 or N1.7 from demonstration datasets using AWS Batch | [Fine-tuning guide](training/gr00t/README.md) |
| GR00T reinforcement learning | Post-train N1.5 on Assemble-Trocar using RLinf and Isaac Sim, with EKS, SageMaker HyperPod or classic SageMaker Training | [RL deployment guide](training/gr00t/rl/README.md) |
| GPU workstation | Develop and evaluate with Amazon DCV, Isaac Sim and Isaac Lab | [Workstation guide](workstation/README.md) |
| Sample dataset | Inspect a demonstration dataset in LeRobot format | [Dataset description](training/sample_dataset/README.md) |

## Getting started

Choose the component for your task and follow its prerequisites before deploying.
Each guide specifies its own infrastructure, model dependencies and cleanup
procedure.

For reinforcement learning, start with the
[architecture views](training/gr00t/rl/ARCHITECTURE.md#backend-architecture-views)
and [minimal HyperPod example](training/gr00t/rl/README.md#minimal-hyperpod-example).
The [monitoring guide](training/gr00t/rl/MONITORING.md) covers CloudWatch and
TensorBoard; the [checkpoint reference](training/gr00t/rl/CHECKPOINTS.md) covers
starting models, recovery state and evaluation metrics.

These are reference samples. Review the selected model and dataset terms,
resource quotas, AWS costs and deployment settings for your environment.

## Security

Review each component's permissions and network configuration before deployment.
For reporting security issues, follow [CONTRIBUTING](CONTRIBUTING.md).

## Reporting Issues

Report defects through [Issues](https://github.com/aws-samples/sample-embodied-ai-platform/issues).
Include the component, revision, configuration and relevant error output, with
credentials and private resource identifiers removed.

## Contributing

Contributions are welcome. Please see [CONTRIBUTING](CONTRIBUTING.md) and [CODE_OF_CONDUCT](CODE_OF_CONDUCT.md).

## License

This project is licensed under the MIT-0 License. See [LICENSE](LICENSE).

## Acknowledgments

- AWS teams and community projects
- NVIDIA Isaac team and open-source contributors
