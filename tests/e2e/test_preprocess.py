"""E2E Test the preprocess cli"""

from pathlib import Path

from accelerate.test_utils import execute_subprocess_async

from axolotl.utils.dict import DictDefault

from tests.constants import ALPACA_DATASET_CONFIG
from tests.e2e.utils import write_yaml_config

AXOLOTL_ROOT = Path(__file__).parent.parent.parent


class TestPreprocess:
    """test cases for preprocess"""

    def test_w_deepspeed(self, temp_dir):
        """make sure preproces doesn't choke when using deepspeed in the config"""
        cfg = DictDefault(
            base_model="Qwen/Qwen2.5-0.5B",
            sequence_len=2048,
            val_set_size=0.01,
            datasets=[ALPACA_DATASET_CONFIG],
            num_epochs=1,
            micro_batch_size=2,
            gradient_accumulation_steps=1,
            output_dir=temp_dir,
            learning_rate=0.00001,
            optimizer="adamw_torch_fused",
            lr_scheduler="cosine",
            flash_attention=True,
            bf16="auto",
            deepspeed=str(AXOLOTL_ROOT / "deepspeed_configs/zero1.json"),
            dataset_prepared_path=temp_dir + "/last_run_prepared",
        )

        config_path = write_yaml_config(temp_dir, cfg)

        execute_subprocess_async(
            [
                "axolotl",
                "preprocess",
                str(config_path),
            ]
        )

        assert (Path(temp_dir) / "last_run_prepared").exists()
