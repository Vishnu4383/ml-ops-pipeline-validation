import os
import logging
from pipeline import DataPipeline
from config import config
from sklearn.ensemble import IsolationForest

os.makedirs("logs",exist_ok=True)
logging.basicConfig(
    filename=config.LOGS_PATH,
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)

def main():
    logging.info("Initializing pipeline execution...")
    
    #Generate database
    pipeline=DataPipeline()
    pipeline.create_data_and_store()

    #Pass through validation checks
    try:
        processed_data=pipeline.load_and_validate_data()
        logging.info(f"Verification complete, with dimentsions: {processed_data.shape}. Nulls imputedd")
    except ValueError as e:
        logging.error(f"Validation FAILED: {str(e)}")
        print(f"ERROR VALIDATING: {str(e)}")
        return
    
    print("Passing data through model... ")
    model=IsolationForest(n_estimators=config.NUM_TREES,random_state=42)
    model.fit(processed_data)
    preds=model.predict(processed_data)

    #by default, isolation forest returns 1 for normal data points and -1 for outliers/anomalies.
    anomalies=(preds==-1).sum()

    logging.info(f"Complete... Total records: {len(processed_data)} and Anomalies: {anomalies}")
    print(f"Logs saved to: {config.LOGS_PATH}")

if __name__=="__main__":
    main()