# I eliminated the need for hardcoded variable values by bringing them into an immutable Python dataclass.
import os
from dataclasses import dataclass
@dataclass(frozen=True)
class Pipeline:
    RAW_DATA_IS_IN: str ="raw_data.csv"
    PROCESSED_DATA_IS_IN: str="processed_data.csv"
    MODEL: str="isolation_forest"
    NUM_TREES: int=100
    LOGS_PATH: str=os.path.join("logs","pipeline_logs.log")

config=Pipeline()