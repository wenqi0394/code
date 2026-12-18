"""Train and evaluate RANGE-ST on the human breast cancer slice."""

from training import run
import hydra
from omegaconf import DictConfig


@hydra.main(version_base="1.3", config_path="configs", config_name="human_breast_cancer")
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
