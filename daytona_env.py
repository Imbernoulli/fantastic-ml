"""Run FantasticML tasks on Daytona GPU sandboxes with Harbor.

Each GPU task has an ``environment/docker-compose.yaml`` and a ``tests/docker-compose.yaml``
that only reserve the task's GPUs and set the size of ``/dev/shm`` for a local Docker run.
Harbor's Daytona environment runs every task that has a ``docker-compose.yaml`` in a
Docker-in-Docker sandbox, where GPUs are not available, so it refuses these tasks.
``DaytonaGPUEnvironment`` runs them as Harbor runs a task without a compose file: in one
sandbox from the task's image or ``Dockerfile``, with the GPU count and types from
``task.toml``. A compose file that does anything else is left to Harbor.

From the repository root, with Harbor 0.25.0 and its ``daytona`` extra installed:

    export DAYTONA_API_KEY=...
    PYTHONPATH=. harbor run -p tasks/<task> -a <agent> -e daytona_env:DaytonaGPUEnvironment

One option, ``--ek gpu_types=H100,H200``: the GPU types a trial may get, in this order, in
place of the types in ``task.toml``. The task's time limits assume the type ``task.toml`` names.
"""

from pathlib import Path

import yaml
from harbor.environments.daytona import DaytonaEnvironment


def only_reserves_gpus(compose_file: Path) -> bool:
    """True when the compose file defines only the ``main`` service and that service sets
    nothing but one NVIDIA GPU reservation and, optionally, ``shm_size``."""
    try:
        document = yaml.safe_load(compose_file.read_text())
        services = document["services"]
        main = services["main"]
        (device,) = main["deploy"]["resources"]["reservations"]["devices"]
        return (
            set(document) == {"services"}
            and set(services) == {"main"}
            and set(main) <= {"deploy", "shm_size"}
            and main["deploy"] == {"resources": {"reservations": {"devices": [device]}}}
            and device.get("driver") == "nvidia"
            and "gpu" in device.get("capabilities", [])
        )
    except Exception:
        return False


class DaytonaGPUEnvironment(DaytonaEnvironment):
    """Harbor's Daytona environment, with a GPU-only compose file run as one GPU sandbox."""

    def __init__(self, *args, gpu_types=None, **kwargs):
        if gpu_types:
            names = gpu_types.split(",") if isinstance(gpu_types, str) else gpu_types
            names = [str(name).strip() for name in names if str(name).strip()]
            kwargs["task_env_config"] = kwargs["task_env_config"].model_copy(update={"gpu_types": names})
        super().__init__(*args, **kwargs)

    def _validate_definition(self):
        # DaytonaEnvironment.__init__ sets _compose_mode when docker-compose.yaml exists,
        # reaches this method through the base class's __init__, and only afterwards
        # chooses the sandbox type and checks the GPU request against _compose_mode.
        if (
            self._compose_mode
            and not self.extra_docker_compose_paths
            and only_reserves_gpus(self.environment_dir / "docker-compose.yaml")
        ):
            self._compose_mode = False
        super()._validate_definition()
