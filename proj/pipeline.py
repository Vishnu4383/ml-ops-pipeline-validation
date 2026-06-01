# To create an artificial data source that mimics real world engineering sensor data, with null, variable feature counts, etc.
import numpy as np
import pandas as pd
from config import config

class DataPipeline:
    def __init__(self):
        self.feature_names=['temperature','vibration','speed','voltage']

    def create_data_and_store(self,num_records: int=500) -> None:
        np.random.seed(489)
        data = {
            'temperature': np.random.normal(loc=72, scale=12, size=num_records),
            'vibration': np.random.normal(loc=5.3, scale=1.2, size=num_records),
            'speed': np.random.normal(loc=1349.7, scale=191, size=num_records),
            'voltage': np.random.normal(loc=204, scale=12, size=num_records)            
        }
        df=pd.DataFrame(data)

        df.iloc[15,0]=np.nan
        df.iloc[84,2]=np.nan
        df.iloc[24,2]=np.nan
        df.iloc[153,3]=np.nan
        df.iloc[422,1]=np.nan

        df.to_csv(config.RAW_DATA_IS_IN,index=False)
        print(f"Database file generated and stored at {config.RAW_DATA_IS_IN}.")

    def load_and_validate_data(self) -> pd.DataFrame:
        df=pd.read_csv(config.RAW_DATA_IS_IN)

        # Validation condition 1: Feature size check
        if len(df.columns) != len(self.feature_names):
            raise ValueError(f"FATAL ERROR: Expected {len(self.feature_names)} features but got {len(df.columns)} features.")
        
        # Validation condition 2: Imputing
        for column in df.columns:
            if df[column].isnull().any():
                median=df[column].median()
                df[column]=df[column].fillna(median)
        
        return df